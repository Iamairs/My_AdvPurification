"""Controls for centered crops and nonlinear forward VP noise levels."""

import torch

from .routing import allocate, attention


def centered_rotation(field):
    return field.flip((-1, -2))


def time_variance(t, alpha):
    """Nominal noise variance from count 0 through N, with linear interpolation."""
    loss = 1 - alpha
    padded = torch.cat((loss.new_zeros(1), loss))
    lower = t.floor().long().clamp(0, len(loss) - 1)
    return torch.lerp(padded[lower], padded[lower + 1], t - lower)


def equivalent_time(t, alpha):
    """Invert the per-image mean variance. The local interpolant retains gradients."""
    loss = 1 - alpha
    padded = torch.cat((loss.new_zeros(1), loss))
    power = time_variance(t, alpha).mean((-2, -1), keepdim=True)
    lo = torch.searchsorted(padded, power, right=True).sub(1).clamp(0, len(loss) - 1)
    frac = (power - padded[lo]) / (padded[lo + 1] - padded[lo])
    return lo + frac


@torch.no_grad()
def template(x, clf, batch):
    # Mean of the native 16x16 salience maps before re-centering and rescaling.
    obs = torch.cat([attention(clf, v) for v in x.split(batch)])
    return allocate(obs.mean(0, keepdim=True), x.shape[-2:])


def position_controls(g, w, static, alpha, high=150, delta=60):
    if static.shape != (1, 1, *w.shape[-2:]) or g.shape != (len(w), 1, 1, 1):
        raise ValueError("Expected per-image scalars and a single training template")
    field = 1 + g * (high - 1 + delta * w)
    equal = equivalent_time(field, alpha)
    return {
        "rotated": centered_rotation(field),
        "template": 1 + g * (high - 1 + delta * static),
        "same_power": equal.expand_as(field),
    }
