"""用稳定的低噪修正尺度限制末图改动，独立对照位置和纹理。"""
from __future__ import annotations

import torch

from . import coupling as c, refinement as f, sampler as s

# 前三项沿用同一条 20 步路径。随后两个便宜对照完全不走反向过程。
LIMIT = ("limited", "same_energy", "misplaced", "weak_noise", "weak_signed")
SPATIAL = ("dark", "bright", "dark_shift", "dense", "smooth", "detail", "contrast", "contrast_flat")
# matched_dark 仅匹配实测强度，其余无需完整路径，幅度由稳定的低噪修正给出。
GAUSSIAN = ("matched_dark", "dark_noise", "bright_noise", "shifted_noise", "dim_constant")
SKIP_PATH = ("weak_noise", "weak_signed")+GAUSSIAN[1:]
PLANS = LIMIT+SPATIAL+GAUSSIAN


def amplitude(x):
    return s.local_avg(x.square(), 5)


def stabilize(value, reference, eps=1.e-6):
    return (amplitude(value).clamp_min(1.e-16)/(amplitude(reference)+eps)).sqrt().clamp(max=1.)


def limited(x, q, plus, z, low_odd, method):
    """以原图到弱锚一半的实际变化幅度限制局部修正。除最后两种，均需完整反向过程。"""
    scale = .5*(q-x)
    if method == "weak_noise":
        return f.match_energy(z, scale)
    if method == "weak_signed":
        return f.match_energy(low_odd, scale)
    change = plus-q
    w = stabilize(scale, change)
    if method == "limited":
        return w*change
    if method == "same_energy":
        return f.match_energy(change, w*change)
    if method == "misplaced":
        return f.match_energy(s.shifted(w)*change, w*change)
    raise ValueError(method)


def regional(x, plus, minus, method):
    """正负两条完整路径的半差。名义强度在最终裁剪之前匹配。"""
    odd = (plus-minus)*.5
    if method in ("contrast", "contrast_flat"):
        mean = (plus+minus)*.5
        w = stabilize(odd, mean)
        return w*odd if method == "contrast" else f.match_energy(odd, w*odd)
    plan = f.dc.Plan(fraction=.15)
    with torch.no_grad():
        light = s.local_avg(x, 5)
        mask = f.dc.select(-light, plan)
        other = f.dc.select(light, plan)
    base = mask*odd
    if method == "dark":
        return base
    if method == "bright":
        source = other*odd
    elif method == "dark_shift":
        source = s.shifted(mask)*odd
    elif method == "dense":
        source = odd
    elif method == "smooth":
        source = s.local_avg(odd, 5)
    elif method == "detail":
        source = odd-s.local_avg(odd, 5)
    else:
        raise ValueError(method)
    return f.match_energy(source, base)


def residual(x, q, plus, minus, z, low_odd, method):
    if method in GAUSSIAN:
        with torch.no_grad():
            plan = f.dc.Plan(fraction=.15)
            light = s.local_avg(x, 5)
            mask = f.dc.select(light if method == "bright_noise" else -light, plan)
            if method == "shifted_noise":
                mask = s.shifted(mask)
        target = .5*(q-x)
        if method == "matched_dark":
            target = mask*(plus-minus)*.5
        signal = mask if method == "dim_constant" else mask*z
        return f.match_energy(signal, target)
    if method in LIMIT:
        return limited(x, q, plus, z, low_odd, method)
    return regional(x, plus, minus, method)


def purify(purifier, x, z, method="limited"):
    """单份权重的可微推理，不依赖评审样本、读者、标签或已缓存末图。"""
    if method not in PLANS:
        raise ValueError(method)
    obs = purifier.observe(x, z, c.PLAN)
    anchor = (x+2*s.projected(obs, 5)).clamp(0., 1.)
    plus = minus = None
    if method not in SKIP_PATH:
        plus = c.inject(purifier, x, z, obs.second+obs.odd)
    if method in SPATIAL or method == "matched_dark":
        minus = c.inject(purifier, x, -z, obs.second-obs.odd)
    d = residual(x, anchor, plus, minus, z, obs.odd, method)
    return (anchor+d).clamp(0, 1)
