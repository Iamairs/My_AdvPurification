"""Perturbation epsilon model matching the AAOpt public training architecture."""
from __future__ import annotations

import torch

from ...common.models.upstream import guided_package


def perturbation_unet(channels, size):
    if (channels, size) not in ((1, 128), (3, 32)):
        raise ValueError("Unexpected image layout")
    unet, _ = guided_package()
    # In the paper's code 16 is a downsampling factor. Only the middle attention
    # block is reached by the four-level UNet. The same layout is used for SAR.
    return unet.UNetModel(
        image_size=size, in_channels=channels, out_channels=channels,
        model_channels=64, num_res_blocks=2, channel_mult=(1, 2, 2, 2),
        attention_resolutions=(16,), num_heads=4, dropout=0.1,
        use_scale_shift_norm=False, use_new_attention_order=False,
    )


def schedule(device):
    betas = torch.linspace(0.0001, 0.02, 1000, dtype=torch.float64)
    alpha = torch.cumprod(1-betas, dim=0)
    return torch.stack((alpha.sqrt(), (1-alpha).sqrt()), dim=-1).to(device)


def corrupt(residual, times, noise, table):
    """Match the upstream sampler's FP64 coefficients and FP32 output."""
    c = table[times].view(-1, 2, 1, 1, 1)
    return (c[:, 0]*residual + c[:, 1]*noise).float()
