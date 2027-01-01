"""在每个局部窗口保留指定比例的符号相关细节，并投影到两路平均对比度。"""
from __future__ import annotations

import torch

from . import moment_restore as m, sampler as s


def match(pos, neg, weight, window=5, *, mean_mix=False, project=True):
    """weight 控制相对于局部平均图保留的正号纹理。均值仍用两路平均，除非显式做对照。"""
    v = m.measure(pos, neg, window)
    if weight == "uncertainty":
        ratio = v.lost/(v.lost+v.var).clamp_min(1.e-8)
    elif isinstance(weight, (int, float)) and 0 <= weight <= 1:
        ratio = weight
    else:
        raise ValueError("保留率需要在 [0,1] 范围内，或使用局部能量占比")
    half_mu = s.local_avg(v.half, window)
    structure = v.texture
    stochastic = v.half-half_mu
    texture = structure+ratio*stochastic
    if project:
        cov = s.local_avg(v.center*v.half, window)-v.mu*half_mu
        current = (v.var+2*ratio*cov+ratio**2*v.lost).clamp_min(0.)
        # 同一中心所对应的完整窗口内使用相同系数。输出只取各自窗口的中心点。
        scale = ((v.var+v.lost+1.e-8)/(current+1.e-8)).sqrt()
        texture = texture*scale
    mu = v.mu+ratio*half_mu if mean_mix else v.mu
    return (mu+texture).clamp(0., 1.)
