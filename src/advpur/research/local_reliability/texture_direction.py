"""固定局部均值与方差，替换标准化纹理方向。仅用于检验保真与判别冲突。"""
from __future__ import annotations

import torch

from . import moment_restore as m


def project(reference, mean, variance, window=5):
    """每个窗口最接近 reference 的定矩解，返回各窗口中心的值。
    输入常量时用目标均值，平坦目标的纹理系数为零。
    """
    if (reference.ndim != 4 or reference.shape[1] != 1 or
            reference.shape != mean.shape or reference.shape != variance.shape):
        raise ValueError("需要形状匹配的单通道纹理图、均值和方差")
    center, power = m.moments(reference, window)
    valid = (power > 1.e-8) & (variance > 1.e-8)
    gain = (variance.clamp_min(1.e-8)/power.clamp_min(1.e-8)).sqrt()
    delta = torch.where(valid, (reference-center)*gain, 0.)
    return (mean+delta).clamp(0, 1)
