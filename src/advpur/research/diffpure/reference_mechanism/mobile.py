"""Spatially pooled readouts for the pinned grayscale MobileNet-v1."""
import torch

from ..trajectory_reference import moments


STAGES = (20, 32, 68, 80)
CHANNELS = (128, 256, 512, 1024)


def responses(model, x):
    """Call the model's normalizer once and capture the end of each resolution."""
    z = model[0](x)
    collected = []
    for i, layer in enumerate(model[1]):
        z = layer(z)
        if i in STAGES:
            collected.append(moments(z))
    if [v.size(1) for v in collected] != [2*n for n in CHANNELS] or z.shape != (len(x), 10):
        raise ValueError("Unexpected MobileNet stages")
    return torch.cat(collected, dim=1), z


def select(stats, layers="123"):
    parts = stats.split([2*c for c in CHANNELS], dim=-1)
    return [parts[int(i)-1][:, None] for i in layers]
