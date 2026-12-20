"""Bounded contrast-aware corrections to the denoised estimate along DDIM."""

import torch
from torch import nn
import torch.nn.functional as F

from .bias import box
from .profile_interval import contrast


class StepCorrection(nn.Module):
    """Predict broad offsets and contrast changes with a bounded image-domain edit."""

    def __init__(self, cap=4 / 255):
        super().__init__()
        self.cap = cap
        self.predict = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=4, dilation=4),
            nn.SiLU(),
            nn.Conv2d(24, 2, 1),
        )
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, observed, estimated, timestep):
        def pool(x):
            return F.avg_pool2d(x, 4)

        cue = contrast(observed) - contrast(estimated)
        time = timestep[:, None, None, None].to(observed) / 179
        pixel_time = time.expand_as(pool(observed))
        context = torch.cat(
            (
                (pool(observed) - 0.33) * 10,
                (pool(estimated) - 0.33) * 10,
                pool(cue) * 32,
                pixel_time,
            ),
            1,
        )
        channels = F.interpolate(
            self.predict(context).tanh(),
            size=observed.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        slow, signed_gain = channels.chunk(2, dim=1)
        detail = signed_gain * (contrast(estimated) * 32).clamp(-1, 1)
        return self.cap * (slow + detail - box(detail, 17)).tanh()


def ddim_transition(state, clean_signed, alpha, alpha_next):
    a = float(alpha)
    ap = float(alpha_next)
    noise = (state - a**0.5 * clean_signed) / (1 - a) ** 0.5
    return ap**0.5 * clean_signed + (1 - ap) ** 0.5 * noise


def refine_reverse(purifier, state, observed, adapter, steps, weights=None):
    """Frozen score model. The adjusted clean estimate is used in every transition."""
    timeline = (
        torch.linspace(0, purifier.noise_steps - 1, steps).round().long().tolist()
    )
    if weights is not None and len(weights) != steps:
        raise ValueError("One correction weight per DDIM evaluation is required")
    process = purifier.process
    for index in reversed(range(len(timeline))):
        i = timeline[index]
        past = timeline[index - 1] if index else -1
        t = torch.full((len(state),), i, device=state.device, dtype=torch.long)
        clean = process.p_mean_variance(
            purifier.noise_model, state, t, clip_denoised=True
        )["pred_xstart"]
        weight = 1.0 if weights is None else weights[index]
        if adapter is not None and weight:
            estimate = (clean + 1) * 0.5
            clean = (
                2 * (estimate + weight * adapter(observed, estimate, t)).clamp(0, 1) - 1
            )
        state = ddim_transition(
            state,
            clean,
            process.alphas_cumprod[i],
            process.alphas_cumprod[past] if past >= 0 else 1.0,
        )
    return (state + 1) * 0.5
