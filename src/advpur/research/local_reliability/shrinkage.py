"""同场两条净化轨迹的局部差异收缩。无需输入图像的统计量。"""
from __future__ import annotations

import torch

from . import moment_restore as m, sampler as s


def weight(v, kind):
    """lost 为局部半差方差，var 为局部均值图方差。"""
    total = (v.var+v.lost).clamp_min(1.e-8)
    if kind == "share":
        return v.lost/total
    if kind == "negative":
        return (v.lost-v.var).relu()/total
    if kind == "power":
        return (v.lost/total).square()
    if kind == "std":
        return (1.-(v.var/total).clamp_min(1.e-12).sqrt()).clamp_min(0.)
    raise ValueError(kind)


def texture(v, w, window=5):
    """局部可变收缩后，重测实际窗口内的方差，再沿同一纹理方向补回缺口。"""
    candidate = v.center+w*v.half
    mu, current = m.moments(candidate, window)
    gain = ((v.var+v.lost+1.e-8)/(current+1.e-8)).sqrt()
    return (mu+gain*(candidate-mu)).clamp(0., 1.)


def dual(chain, y, z, *, level=120, kind="negative", window=5):
    pos, neg = m.consensus.paired_outputs(chain, y, z, level=level)
    v = m.measure(pos, neg, window)
    return texture(v, weight(v, kind), window)
