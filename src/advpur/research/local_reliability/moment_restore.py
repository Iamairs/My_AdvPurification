"""配对扩散采样的局部对比度约束。推理只取两个净化输出的矩。"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch

from . import consensus, sampler as s


@dataclass
class Contrast:
    center: torch.Tensor
    half: torch.Tensor
    mu: torch.Tensor
    var: torch.Tensor
    lost: torch.Tensor

    @property
    def texture(self):
        return self.center-self.mu

    def gain(self, fraction=1.):
        if not isfinite(fraction) or fraction < 0.:
            raise ValueError("方差补偿比例必须为非负有限数")
        # 常量区域没有可恢复的纹理方向，分母下限避免除零。
        return (1.+fraction*self.lost/self.var.clamp_min(1.e-8)).sqrt()

    def restored(self, fraction=1.):
        return (self.center+(self.gain(fraction)-1)*self.texture).clamp(0, 1)


def moments(x, window):
    if window is None:
        mean = x.mean((-2, -1), keepdim=True)
        return mean, (x-mean).square().mean((-2, -1), keepdim=True)
    if window < 3 or window % 2 == 0:
        raise ValueError("需要至少三个像素的奇数边长")
    mean = s.local_avg(x, window)
    return mean, (s.local_avg(x.square(), window)-mean.square()).clamp_min(0.)


def measure(pos, neg, window=5):
    if pos.ndim != 4 or pos.shape != neg.shape or pos.size(1) != 1:
        raise ValueError("需要两组同形状的单通道图像")
    center, half = .5*(pos+neg), .5*(pos-neg)
    mu, var = moments(center, window)
    _, lost = moments(half, window)
    return Contrast(center, half, mu, var, lost)


def purify(chain, y, z, *, level=120, window=5):
    """同一权重、同一高斯场，每次输出一张浮点图，保留到输入的梯度。"""
    pos, neg = consensus.paired_outputs(chain, y, z, level=level)
    return measure(pos, neg, window).restored()
