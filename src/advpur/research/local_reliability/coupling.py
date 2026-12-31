"""拆开低噪预测和反向采样各自的权重。交换权重仅作归因，不属于单模型方案。"""
from __future__ import annotations

import torch

from . import sampler as s
from .refinement import positive_only


PAIRED, CLEAN, WIDE = "direct75_20", "shared", "direct75_120"
# (提供时标 1 残差的先验, 提供 19 到 0 完整路径的先验)
WEIGHTS = {"shared_positive": (CLEAN, CLEAN), "wide_positive": (WIDE, WIDE),
           "paired_to_clean": (PAIRED, CLEAN), "clean_to_paired": (CLEAN, PAIRED)}
CONTROLS = ("shift_even", "shift_odd", "gaussian_only", "mirror", "symmetric")
PLAN = s.Plan(field="uniform", reference="single")


def residual(purifier, y, z):
    """直接求低噪预测与输入之差。时标固定 1，和所有权重使用的采样器相同。"""
    board = s.Schedule(purifier.process, PLAN.level)
    t = PLAN.probe
    a, b = board.ab[t]
    state = a*(2*y-1)+b*z
    inv, ratio = board.inv[t]
    clean = (.5+.5*(inv*state-ratio*purifier.epsilon(state, t))).clamp(0, 1)
    return clean-y


def inject(purifier, y, z, correction):
    zero = torch.zeros_like(correction)
    return purifier.run(y, z, PLAN, s.Response(zero, correction, zero))


def exchange(probe, path, y, z):
    if probe is path:
        return positive_only(path, y, z)
    return inject(path, y, z, residual(probe, y, z))


def controls(purifier, y, z, requested, *, plus=None):
    """只复用这一张图上的同一个场。plus 可来自上一阶段等价的 21 次前向缓存。"""
    if not set(requested) <= set(CONTROLS):
        raise ValueError("未登记的耦合对照")
    values = {}
    if {"shift_even", "shift_odd"}.intersection(requested):
        a, b = residual(purifier, y, z), residual(purifier, y, -z)
        even, odd = .5*(a+b), .5*(a-b)
        for key in ("shift_even", "shift_odd"):
            if key in requested:
                d = (s.shifted(even)+odd if key == "shift_even" else even+s.shifted(odd))
                values[key] = inject(purifier, y, z, d)
    if "gaussian_only" in requested:
        # 将探针网络的 epsilon 预测置零，保留相同档位的正向加噪与 [0,1] 裁剪。
        a, b = s.Schedule(purifier.process, PLAN.level).ab[PLAN.probe]
        d = (y+(.5*b/a)*z).clamp(0, 1)-y
        values["gaussian_only"] = inject(purifier, y, z, d)
    if {"symmetric", "mirror"}.intersection(requested):
        minus = positive_only(purifier, y, -z)
        if "mirror" in requested:
            values["mirror"] = minus
        if "symmetric" in requested:
            if plus is None:
                plus = positive_only(purifier, y, z)
            if plus.shape != minus.shape or plus.device != minus.device:
                raise ValueError("正负路径输入形状或设备不同")
            values["symmetric"] = (plus+minus)*.5
    return values
