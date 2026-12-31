"""One diffusion model, unchanged DDIM update, and optional local output preconditioning."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ...semantic_reverse.paired_path import Schedule
from . import moments as mo

METHODS = ("direct", "condition", "global", "gaussian", "paired")
CONDITIONAL = METHODS[1:]


def add_channels(unet, extra=2):
    """Preserve the published single-channel initial function exactly in real arithmetic."""
    old = unet.input_blocks[0][0]
    if not isinstance(old, nn.Conv2d) or old.in_channels != 1 or old.groups != 1:
        raise ValueError("Expected the original linear MSTAR U-Net")
    new = nn.Conv2d(1+extra, old.out_channels, old.kernel_size, old.stride, old.padding, old.dilation,
                    bias=old.bias is not None, device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :1].copy_(old.weight)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    new.requires_grad_(old.weight.requires_grad)
    unet.input_blocks[0][0] = new


def context(y, record, method, *, shift=0, swap=False):
    if method == "direct":
        return ()
    if method not in CONDITIONAL:
        raise ValueError(method)
    w = record["window"]
    m, s = mo.stats(y, w, shift)
    if swap:
        # Negative control: misregister the scale map, always retaining the actual mean.
        s = torch.roll(s, (s.shape[-2]//2, s.shape[-1]//2), (-2, -1))
    cond = mo.full(torch.cat((2*m-1, 2*s), 1), w, shift)
    if method == "condition":
        return (cond,)
    b, slope, remainder = mo.maps(s, record, method)
    return cond, m, b, slope, remainder


def equivalent_epsilon(state, estimate, ab, ctx, window, shift=0):
    """Return epsilon with x0 = m + k (u-m) − r * estimate in [0,1] units, before clipping."""
    if len(ctx) <= 1:
        return estimate
    a, b = ab
    sigma = b/(2*a)
    _, m, variance, slope, remainder = ctx
    gain, scale = mo.coefficients(variance, slope, remainder, sigma)
    m, gain, scale = mo.full(torch.cat((m, gain, scale), 1), window, shift).chunk(3, 1)
    return ((1-gain)*((state/a+1)*.5-m)+scale*estimate)/sigma


class Denoiser(nn.Module):
    def __init__(self, unet, process, record, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        if method in CONDITIONAL:
            add_channels(unet)
        self.unet, self.process = unet, process
        self.method, self.record = method, record

    def epsilon(self, state, time, ab, cond, shift=0):
        x = torch.cat((state, cond[0]), 1) if cond else state
        estimate = self.unet(x, time)[:, :1].float()
        return equivalent_epsilon(state, estimate, ab, cond, self.record["window"], shift)

    def forward(self, y, noise, level, *, shift=0, swap=False, record_step=None):
        if y.shape != noise.shape or y.ndim != 4 or y.shape[1] != 1:
            raise ValueError("One matched Gaussian field per input")
        cond = context(y, self.record, self.method, shift=shift, swap=swap)
        board = Schedule(self.process, level)
        state = board.start(y, noise)
        for j, t in enumerate(board.grid):
            clock = torch.full((len(y),), t, dtype=torch.long, device=y.device)
            if torch.is_grad_enabled() and state.requires_grad:
                eps = checkpoint(self.epsilon, state, clock, board.ab[t], cond, shift, use_reentrant=False)
            else:
                eps = self.epsilon(state, clock, board.ab[t], cond, shift)
            state, clean = board.advance(state, eps, j)
            if record_step is not None:
                record_step(j, t, state, (clean+1)*.5)
        return ((state+1)*.5).clamp(0, 1)
