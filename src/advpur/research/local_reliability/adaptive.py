"""从单一配对 U-Net 的同场正负预测中提取逐图观测，所有 RMS 按 0 到 255 的灰度计。"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .sampler import Purifier, Schedule


def rms(x):
    return x.flatten(1).square().mean(1).clamp_min(1.e-16).sqrt()


def cosine(a, b):
    return (a*b).flatten(1).mean(1)/(rms(a)*rms(b)).clamp_min(1.e-12)


@dataclass
class Probe:
    even: torch.Tensor
    odd: torch.Tensor

    @property
    def correction(self):
        return self.even+self.odd

    def features(self):
        r, s = rms(self.even), rms(self.odd)
        return dict(stable=255*r, fluctuating=255*s, ratio=r/s, total=255*rms(self.correction))


def observe(chain: Purifier, y, z, t=1):
    """只使用本张待净化图和入口场。正负扰动共享同一时标。"""
    schedule = Schedule(chain.process, 120)
    if not 0 <= t < 120 or y.shape != z.shape or y.ndim != 4 or y.shape[1] != 1:
        raise ValueError("需要同形的单通道输入和高斯场及有效时标")
    a, b = schedule.ab[t]
    inv, ratio = schedule.inv[t]

    def predict(noise):
        state = a*(2*y-1)+b*noise
        return (.5+.5*(inv*state-ratio*chain.epsilon(state, t))).clamp(0, 1)

    plus, minus = predict(z), predict(-z)
    return Probe(.5*(plus+minus)-y, .5*(plus-minus))
