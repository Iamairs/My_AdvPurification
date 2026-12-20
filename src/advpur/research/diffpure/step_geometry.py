"""Bounded contrast-aware corrections to the denoised estimate along DDIM."""

import torch
from torch import nn
import torch.nn.functional as F

from .bias import box
from .profile_interval import contrast


class StepCorrection(nn.Module):
    """Predict broad offsets and contrast changes with a bounded image-domain edit."""

    def __init__(self, cap=4 / 255, detail_only=False):
        super().__init__()
        self.cap = cap
        self.detail_only = detail_only
        self.predict = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=4, dilation=4),
            nn.SiLU(),
            nn.Conv2d(24, 1 if detail_only else 2, 1),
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
        if self.detail_only:
            slow, signed_gain = 0, channels
        else:
            slow, signed_gain = channels.chunk(2, dim=1)
        detail = signed_gain * (contrast(estimated) * 32).clamp(-1, 1)
        return self.cap * (slow + detail - box(detail, 17)).tanh()


def ddim_transition(state, clean_signed, alpha, alpha_next):
    a = float(alpha)
    ap = float(alpha_next)
    noise = (state - a**0.5 * clean_signed) / (1 - a) ** 0.5
    return ap**0.5 * clean_signed + (1 - ap) ** 0.5 * noise


def ddim_steps(total, steps):
    if not 1 <= steps <= total:
        raise ValueError("DDIM steps must fit the sampling interval")
    return torch.linspace(0, total - 1, steps).round().long().tolist()


def direct_gain(alpha, alpha_next):
    a, ap = float(alpha), float(alpha_next)
    return ap**0.5 - ((1 - ap) * a / (1 - a)) ** 0.5


def gain_schedule(purifier, timeline):
    alphas = purifier.process.alphas_cumprod
    return [
        direct_gain(alphas[i], alphas[timeline[j - 1]] if j else 1.0)
        for j, i in enumerate(timeline)
    ]


def action_matched_weights(weights, gain, target_gain):
    direct = sum(w * k for w, k in zip(weights, gain))
    if (
        len(weights) != len(gain)
        or direct <= 0
        or target_gain <= 0
        or target_gain > direct + 1e-10
    ):
        raise ValueError(
            "The matched schedule must stay within the original per-step caps"
        )
    return [float(w * target_gain / direct) for w in weights]


def refine_reverse(
    purifier,
    state,
    observed,
    adapter,
    steps,
    weights=None,
    budget=None,
    return_action=False,
):
    """Frozen score model. The adjusted clean estimate is used in every transition."""
    timeline = ddim_steps(purifier.noise_steps, steps)
    if weights is not None and (
        len(weights) != steps or any(not 0 <= w <= 1 for w in weights)
    ):
        raise ValueError("Provide one correction weight in [0,1] per DDIM evaluation")
    process = purifier.process
    gain = gain_schedule(purifier, timeline)
    total_gain = sum(
        k * (1 if weights is None else weights[j]) for j, k in enumerate(gain)
    )
    charge = observed.new_zeros(len(observed))
    if budget is not None:
        budget = torch.as_tensor(budget, device=observed.device, dtype=observed.dtype)
        if (
            budget.ndim > 1
            or budget.numel() not in (1, len(observed))
            or (budget < 0).any()
            or total_gain <= 0
        ):
            raise ValueError(
                "Use nonnegative scalar or per-image budgets with active DDIM corrections"
            )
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
            proposed = (estimate + weight * adapter(observed, estimate, t)).clamp(
                0, 1
            ) - estimate
            if budget is not None:
                # A per-image RMS budget on direct updates, not a bound on the full trajectory.
                norm = proposed.flatten(1).norm(dim=1) / proposed[0].numel() ** 0.5
                limit = budget * weight / total_gain
                projected = (limit / norm.clamp_min(1e-12)).clamp(max=1)
                proposed = proposed * projected[:, None, None, None]
            if return_action:
                charge = (
                    charge
                    + gain[index]
                    * proposed.flatten(1).norm(dim=1)
                    / proposed[0].numel() ** 0.5
                )
            clean = 2 * (estimate + proposed) - 1
        state = ddim_transition(
            state,
            clean,
            process.alphas_cumprod[i],
            process.alphas_cumprod[past] if past >= 0 else 1.0,
        )
    result = (state + 1) * 0.5
    return (result, charge) if return_action else result
