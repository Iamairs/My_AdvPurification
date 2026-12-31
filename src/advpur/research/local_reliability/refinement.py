"""冻结首轮后追加的机制验证。除重放真实 D&C 外，应用于 direct75_20。"""
from __future__ import annotations

from dataclasses import replace

import torch

from ..divide_conquer import sampler as dc
from . import sampler as s

# 只改方向组成，保持 DDIM 输入和时刻相同。
DIRECTIONS = ("odd", "matched_z", "matched_even", "matched_random", "reverse_odd", "actual_positive")
# 两个已经完整净化过的末图 + 正负低噪探针即可计算，复用缓存但无须缓存才能推理。
FUSIONS = ("confidence", "image_confidence", "shift_confidence", "double_anchor",
           "coherence", "positive_confidence", "positive_global", "positive_shift", "positive_anchor",
           "half_mix", "positive_alone", "single_alone", "end_plus", "end_plus_equal", "double_plus")
MASKS = ("response15", "shift_response15", "stable15")


def norm(u):
    return u.square().mean((-2, -1), keepdim=True).clamp_min(1.e-16).sqrt()


def match_energy(u, reference):
    return u*(norm(reference)/norm(u))


def substitute(obs, z, method):
    """matched_z 用原入口场等幅替代奇分量。matched_random 整个修正都换为该场。"""
    r, o = obs.second, obs.odd
    if method == "odd":
        return o
    if method == "matched_z":
        return r+match_energy(z, o)
    if method == "matched_even":
        return match_energy(r, r+o)
    if method == "matched_random":
        return match_energy(z, r+o)
    if method == "reverse_odd":
        return r-o
    raise ValueError(method)


def positive_only(purifier, y, z):
    """同一 U-Net 一次正号预测加完整 20 步，直接去掉负号和另一个时标。"""
    plan = s.Plan(reference="single", field="uniform")
    board = s.Schedule(purifier.process, plan.level)
    a, b = board.ab[plan.probe]
    state = a*(2*y-1)+b*z
    inv, ratio = board.inv[plan.probe]
    estimate = (.5+.5*(inv*state-ratio*purifier.epsilon(state, plan.probe))).clamp(0, 1)
    delta = estimate-y
    # single 仅访问第二分量，零值不参与估计。
    zeros = torch.zeros_like(delta)
    return purifier.run(y, z, plan, s.Response(zeros, delta, zeros))


def intervention(purifier, y, z, obs, method):
    if method == "actual_positive":
        return positive_only(purifier, y, z)
    plan = s.Plan(reference="single", field="uniform")
    return purifier.run(y, z, plan, replace(obs, second=substitute(obs, z, method)))


def confidence(obs):
    power = s.local_avg(obs.second.square(), 5)
    total = s.local_avg(obs.second.square()+obs.odd.square(), 5)
    return (power/(total+1.e-6)).clamp(0, 1)


def restore(y, out, obs, method):
    """仅对已知末图做连续修正，不宣称改变了 DDIM 的中间状态。"""
    d = obs.second
    weak = (y+d).clamp(0, 1)
    if method == "single_alone":
        return weak
    if method == "positive_alone":
        return (y+d+obs.odd).clamp(0, 1)
    if method in ("end_plus", "end_plus_equal", "double_plus"):
        # 完整轨迹的名义累计量，不等于被后续网络反馈后的实际剂量。
        gain = {"end_plus": 1., "end_plus_equal": 1.59457047941, "double_plus": 2.}[method]
        base = y if method == "double_plus" else out
        return (base+gain*(d+obs.odd)).clamp(0, 1)
    if method == "coherence":
        residual = out-y
        dot = s.local_avg(residual*d, 5)
        aa = s.local_avg(residual.square(), 5)
        bb = s.local_avg(d.square(), 5)
        w = (dot.relu().square()/(aa*bb+1.e-12)).clamp(0, 1)
        weak = (y+(dot/(bb+1.e-6)).clamp(0, 4)*d).clamp(0, 1)
    elif method == "half_mix":
        weak = (y+2*d).clamp(0, 1)
        w = .5
    elif method in FUSIONS:
        r = confidence(obs)
        if method in ("double_anchor", "positive_anchor"):
            w = r
            weak = (y+2*d).clamp(0, 1)
        else:
            w = torch.where(r > 0, r.clamp_min(1.e-16).sqrt(), torch.zeros_like(r))
        if method in ("image_confidence", "positive_global"):
            w = w.mean((-2, -1), keepdim=True)
        elif method in ("shift_confidence", "positive_shift"):
            w = s.shifted(w)
    else:
        raise ValueError(method)
    return (weak+w*(out-weak)).clamp(0, 1)


def fusion_source(method):
    if method not in FUSIONS:
        raise ValueError(method)
    if method in ("end_plus", "end_plus_equal", "double_plus"):
        return "direct20"
    return "positive" if method.startswith("positive_") else "single"


def refine(purifier, y, z, method):
    """可微端到端入口。对照实验里的末图缓存不参与此函数。"""
    if method == "actual_positive":
        return positive_only(purifier, y, z)
    plan = s.Plan(reference="single", field="uniform")
    obs = purifier.observe(y, z, plan)
    if method in DIRECTIONS:
        return intervention(purifier, y, z, obs, method)
    if method.endswith("_alone") or method == "double_plus":
        return restore(y, y, obs, method)
    source = fusion_source(method)
    if source == "direct20":
        plan = replace(plan, stage="plain")
    else:
        plan = replace(plan, reference="positive" if source == "positive" else "single")
    return restore(y, purifier.run(y, z, plan, obs), obs, method)


def response_masks(purifier, y, z):
    """原 D&C 的硬面积规则。只换空间排序，不改后续采样器。"""
    board = s.Schedule(purifier.process, 120)

    def view(t, sign):
        a, b = board.ab[t]
        state = a*(2*y-1)+b*sign*z
        inv, ratio = board.inv[t]
        return ((inv*state-ratio*purifier.epsilon(state, t))*.5+.5).clamp(0, 1)

    def pair(t):
        plus, minus = view(t, 1), view(t, -1)
        return .5*(plus+minus)-y, .5*(plus-minus)

    low, odd_low = pair(40)
    high, odd_high = pair(100)
    # 同向的改动相对随机响应越大，越优先放在强噪区。
    correction = s.local_avg(low*high, 5).clamp_min(0.)
    stochastic = .5*s.local_avg(odd_low.square()+odd_high.square(), 5)
    score = correction/(correction+stochastic+1.e-6)
    spec = dc.Plan(fraction=.15)
    chosen = dc.select(score, spec)
    return {"response15": chosen, "shift_response15": s.shifted(chosen),
            "stable15": dc.select(-score, spec)}


def dc_with_response(purifier, y, method):
    """与既有 D&C 共享随机流。仅硬掩码的离散选择处于梯度图外。"""
    if method not in MASKS:
        raise ValueError(method)
    devices = [y.device.index] if y.is_cuda else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        z = torch.randn_like(y)
        mask = response_masks(purifier, y, z)[method]
    return dc.sample(purifier.model, y, dc.Plan(fraction=.15), mask)
