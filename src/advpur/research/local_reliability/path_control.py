"""使用同一 U-Net 和随机场，单独控制起点、低噪参考和入口幅度。"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch

from . import adaptive, sampler as s


@dataclass(frozen=True)
class PathSpec:
    level: int
    probe: int = 1
    sign_weight: float = 1.
    scale: float = 1.
    amplitude: float = 1.

    def __post_init__(self):
        if (not 20 <= self.level <= 120 or not 0 <= self.probe < self.level or
                not all(isfinite(x) and x >= 0 for x in (self.sign_weight, self.scale, self.amplitude))):
            raise ValueError("非法起点、探针或修正幅度")


def run(chain, y, z, spec, *, obs=None):
    """obs 仅用于在相同输入、场和权重下复用一次正负观测。"""
    plan = s.Plan(prior="direct75_120", level=spec.level, field="uniform", reference="single",
                  scale=spec.scale, stage="path" if spec.scale else "plain", amplitude=spec.amplitude)
    payload = None
    if spec.scale:
        if obs is None:
            obs = adaptive.observe(chain, y, z, spec.probe)
        delta = obs.even+spec.sign_weight*obs.odd
        zero = torch.zeros_like(delta)
        payload = s.Response(zero, delta, zero)
    return chain.run(y, z, plan, payload)
