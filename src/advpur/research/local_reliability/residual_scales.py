"""把同场修正分解为空间尺度，逐图汇总，无位置标签。"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .adaptive import rms


def bands(x):
    """所有有效 2×2 邻域的 Haar 分解，高低频能量按四点平均计。"""
    a, b = x[..., :-1, :-1], x[..., :-1, 1:]
    c, d = x[..., 1:, :-1], x[..., 1:, 1:]
    return ((a+b+c+d)*.25, (a-b+c-d)*.25, (a+b-c-d)*.25, (a-b-c+d)*.25)


def moments(x):
    low, u, v, hh = bands(x)
    mean = lambda a: a.flatten(1).mean(1)
    return torch.stack([mean(low.square()), mean(u.square()+v.square()), mean(hh.square())], 1)


def spectral(x):
    return (moments(x)*255.**2).clamp_min(1.e-12).log()


def contrast(x, y):
    """按局部亮度对共同修正作三等分，不指定目标在哪个位置。只作开发对照。"""
    light = F.avg_pool2d(y, 5, 1, 2, count_include_pad=False).flatten(1)
    order = torch.argsort(light, dim=1, stable=True)
    parts = torch.tensor_split(x.flatten(1).gather(1, order), 3, dim=1)
    return torch.stack([(rms(section)*255).clamp_min(1.e-6).log() for section in parts], 1)


def balance(obs, z, sigma):
    """各频带中观测修正与理想后验风险估计的差。"""
    even, odd = obs.even, obs.odd
    cross = (moments(z+odd)-moments(z-odd))*.25
    return (moments(even)+moments(odd)-sigma*cross)*255.**2
