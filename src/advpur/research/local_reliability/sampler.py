"""单 U-Net、单随机场的跨尺度残差引导。所有公开图像和修正均为 [0,1] 幅度单位。"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..diffpure.semantic_reverse.paired_path import Schedule


@dataclass(frozen=True)
class Plan:
    """level 为起始档数，probe 为零起算的模型时标，均走原有 20 步 DDIM 网格。"""

    prior: str = "direct75_20"
    level: int = 20
    stage: str = "path"
    reference: str = "projected"
    field: str = "local"
    scale: float = 1.
    power: float = .5
    match_mass: bool = False
    probe: int = 1
    window: int = 5
    amplitude: float = 1.

    def __post_init__(self):
        if self.prior not in {"shared", "direct75_20", "direct75_120"}:
            raise ValueError("未知先验")
        if not 20 <= self.level <= 1000 or not 0 < self.probe < self.level:
            raise ValueError("时间档不合法")
        if self.stage not in {"path", "input", "end", "plain", "probe"}:
            raise ValueError("未知干预时机")
        if self.reference not in {"projected", "single", "first", "shift", "global", "positive"}:
            raise ValueError("未知方向估计")
        if self.field not in {"local", "shift", "uniform", "rms", "bright"}:
            raise ValueError("未知噪声分配")
        if self.window <= 0 or not self.window % 2:
            raise ValueError("局部窗口必须是正奇数")
        if any(not isfinite(v) or v < 0 for v in (self.scale, self.power, self.amplitude)):
            raise ValueError("不合法的系数")
        if self.match_mass and self.stage != "path":
            raise ValueError("只有轨迹引导可匹配累计剂量")

    @property
    def needs_reference(self):
        return self.stage != "plain" or self.field != "uniform"


@dataclass
class Response:
    first: torch.Tensor
    second: torch.Tensor
    odd: torch.Tensor

    @classmethod
    def observe(cls, predict, board, image, z, probe):
        """正负场仅用于估计同一输入的响应，不平均分类器输出。"""
        def at(t, sign):
            a, b = board.ab[t]
            state = a*(image*2-1)+b*(sign*z)
            inv, ratio = board.inv[t]
            return (.5+.5*(inv*state-ratio*predict(state, t))).clamp(0, 1)

        plus, minus = at(0, 1.), at(0, -1.)
        high, low = at(probe, 1.), at(probe, -1.)
        return cls((plus+minus)*.5-image, (high+low)*.5-image, (high-low)*.5)


def local_avg(u, window):
    return F.avg_pool2d(u, window, stride=1, padding=window//2, count_include_pad=False)


def shifted(u):
    return u.roll((u.size(-2)//2, u.size(-1)//2), (-2, -1))


def projected(response, window):
    """局部非负最小二乘，加上方向余弦收缩。只使用有符号的偶分量。"""
    a, b = response.first, response.second

    def average(u):
        if window is None:
            return u.mean((-2, -1), keepdim=True)
        return local_avg(u, window)

    aa, ab, bb = average(a.square()), average(a*b), average(b.square())
    slope = (ab/(aa+1.e-6)).clamp(0, 4)
    agreement = ab/((aa.clamp_min(1.e-16)*bb.clamp_min(1.e-16)).sqrt()+1.e-6)
    return slope*agreement.clamp(0, 1)*a


def direction(response, plan):
    if plan.reference == "first":
        return response.first
    if plan.reference == "single":
        return response.second
    if plan.reference == "positive":
        return response.second+response.odd
    value = projected(response, None if plan.reference == "global" else plan.window)
    return shifted(value) if plan.reference == "shift" else value


def risk_amplitude(response, window):
    """局部可靠修正能量占比的平方根。它不是校准过的受攻击概率。"""
    change = projected(response, window).square()
    power = local_avg(change, window)
    total = local_avg(change+response.odd.square(), window)
    # 零输入的幅度为零，常量区的反向导数保持有限。
    return torch.where(power > 0, (power.clamp_min(1.e-16)/(total+1.e-6)).sqrt(),
                       torch.zeros_like(power))


def amplitude(image, response, plan):
    if plan.field == "uniform":
        return torch.ones_like(image)*plan.amplitude
    value = risk_amplitude(response, plan.window)
    if plan.field == "shift":
        value = shifted(value)
    elif plan.field in {"rms", "bright"}:
        # 匹配单图的幅度平方均值，独立于分类器和标签。
        target = value.square().mean((-2, -1), keepdim=True)
        if plan.field == "rms":
            value = target.clamp_min(1.e-16).sqrt().expand_as(image)
        else:
            # 亮点保护。按原亮度反向分配噪声，匹配总幅度平方。
            weight = 1.-image.clamp(0, 1)
            weight = weight+.05
            value = weight*(target.clamp_min(1.e-16)/weight.square().mean((-2, -1), keepdim=True)).sqrt()
    return plan.amplitude*value


def weights(board, power):
    """DDIM 的 x0 修正在观测坐标 x_t/(2a_t)+1/2 上的直接系数。"""
    ratios = [board.ab[t][1]/board.ab[t][0] for t in board.grid]
    return [(1.-q/r)*(r/ratios[0])**power for r, q in zip(ratios, ratios[1:]+[0.])]


def path_gain(board, plan):
    if not plan.match_mass:
        return plan.scale
    return plan.scale*sum(weights(board, .5))/sum(weights(board, plan.power))


class Purifier(nn.Module):
    """不接触标签、干净原片、类别模板或读图网络，保留输入到末图的梯度。"""

    def __init__(self, model, process, *, use_checkpoint=True):
        super().__init__()
        self.model = model
        self.process = process
        self.use_checkpoint = use_checkpoint

    def epsilon(self, state, t):
        clock = torch.full((len(state),), t, device=state.device, dtype=torch.long)
        if self.use_checkpoint and torch.is_grad_enabled() and state.requires_grad:
            out = checkpoint(self.model, state, clock, use_reentrant=False)
        else:
            out = self.model(state, clock)
        if (out.ndim != 4 or out.shape[1] not in (1, 2) or out[:, :1].shape != state.shape):
            raise ValueError("需要单通道 epsilon，可另附方差通道")
        return out[:, :1]

    def observe(self, image, z, plan):
        return Response.observe(self.epsilon, Schedule(self.process, plan.level), image, z, plan.probe)

    def run(self, image, z, plan, obs=None, *, record=None):
        """相同批次的多条消融路径可共用正负探针，实验入口负责权重绑定。"""
        if image.ndim != 4 or image.size(1) != 1 or image.shape != z.shape or image.device != z.device:
            raise ValueError("需要同一设备上形状相同的单通道 BCHW 图像与随机场")
        if not image.is_floating_point() or image.dtype != z.dtype:
            raise ValueError("图像与随机场应为相同精度的浮点数")
        board = Schedule(self.process, plan.level)
        if plan.needs_reference and obs is None:
            obs = self.observe(image, z, plan)
        delta = direction(obs, plan) if plan.stage != "plain" else torch.zeros_like(image)
        if plan.stage == "probe":
            return (image+plan.scale*delta).clamp(0, 1)
        gain = path_gain(board, plan)
        initial = (image+gain*delta).clamp(0, 1) if plan.stage == "input" else image
        field = z*amplitude(image, obs, plan)
        state = board.start(initial, field)
        for j, t in enumerate(board.grid):
            epsilon = self.epsilon(state, t)
            if plan.stage == "path":
                a, b = board.ab[t]
                strength = gain*((b/a)/board.sigma)**plan.power
                epsilon = epsilon-(2*a/b)*delta*strength
            state, predicted = board.advance(state, epsilon, j)
            if record is not None:
                record(j, t, (predicted+1)*.5)
        out = ((state+1)*.5).clamp(0, 1)
        if plan.stage == "end":
            out = (out+gain*delta).clamp(0, 1)
        return out

    def forward(self, image, z=None, plan=Plan()):
        return self.run(image, torch.randn_like(image) if z is None else z, plan)
