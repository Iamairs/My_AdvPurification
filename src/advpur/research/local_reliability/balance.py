"""输入响应与高斯后验风险恒等式的差。不能直接解释为攻击概率或逐图方差。"""
from __future__ import annotations

from .adaptive import rms
from .sampler import Schedule


def statistics(obs, z, sigma):
    """z 为标准正态场，sigma 使用 [0,1] 单位，返回灰度 0 到 255 量纲。"""
    even, odd = obs.even, obs.odd
    scale = 255.**2
    observed = scale*(even.square()+odd.square()).flatten(1).mean(1)
    posterior = scale*sigma*(z*odd).flatten(1).mean(1)
    return dict(stable=rms(even)*255, variation=rms(odd)*255,
                agreement=scale*(even.square()-odd.square()).flatten(1).mean(1),
                observed=observed, posterior=posterior, excess=observed-posterior)


def sigma(chain, index):
    a, b = Schedule(chain.process, 120).ab[index]
    return .5*b/a
