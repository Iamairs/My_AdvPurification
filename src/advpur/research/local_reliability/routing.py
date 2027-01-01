"""用正负场的本图修正内积选择净化起点，用两路净化纹理估计局部对比度。"""
from __future__ import annotations

import torch

from . import adaptive as a, consensus, moment_restore as m, shrinkage


CUTOFF = 3.62377364
INDEX = 12
WINDOW = 5


def strong_mask(estimate, cutoff=CUTOFF):
    """硬分配只在分界外有局部导数。选择依据不读取干净图、分类器或批内邻居。"""
    signal = a.rms(estimate.even)*255
    noise = a.rms(estimate.odd)*255
    return (signal > cutoff) & (signal < noise)


def local_output(pos, neg):
    v = m.measure(pos, neg, WINDOW)
    return shrinkage.texture(v, shrinkage.weight(v, "negative"), WINDOW)


def choose(mask, weak, strong):
    if mask.shape != (len(weak),) or mask.dtype != torch.bool or weak.shape != strong.shape:
        raise ValueError("需要逐图布尔选择和相同尺寸的备选图")
    return torch.where(mask[:, None, None, None], strong, weak)


def purify(chain, y, z, *, method="adaptive", return_level=False):
    """实际推理每个输入只走一个起点，共用两次低噪预测和 20 对反向估计。
    硬分支具有分段梯度，不能据此宣称完整白盒鲁棒性。
    """
    if method not in ("adaptive", "local60", "local120", "contrast120"):
        raise ValueError("未知净化方式")
    if method == "adaptive":
        high = strong_mask(a.observe(chain, y, z, INDEX))
    else:
        high = torch.full((len(y),), method != "local60", device=y.device, dtype=torch.bool)
    out = torch.zeros_like(y)
    for level, mask in [(60, ~high), (120, high)]:
        if not mask.any():
            continue
        idx = torch.where(mask)[0]
        pair = consensus.paired_outputs(chain, y.index_select(0, idx), z.index_select(0, idx), level=level)
        if method == "contrast120":
            result = m.measure(*pair, WINDOW).restored()
        else:
            result = local_output(*pair)
        out = out.index_copy(0, idx, result)
    return (out, 60+60*high.long()) if return_level else out
