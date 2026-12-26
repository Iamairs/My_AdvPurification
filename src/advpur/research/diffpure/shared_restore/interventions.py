"""Oracle-only ablations separating literal pixel restoration from the rest of an edit."""
import torch
from torch.nn import functional as F


def split(x, z, clean):
    """Split each coordinate at the line segment from input to clean. No optimization."""
    if not (x.shape == clean.shape == z.shape and x.ndim == 4):
        raise ValueError("A clean counterpart is required per observation")
    e, d = clean-x, z-x
    zero = torch.zeros_like(e)
    towards = torch.minimum(torch.maximum(d, torch.minimum(e, zero)), torch.maximum(e, zero))
    other = d-towards
    return towards, other


def diagnostics(x, z, clean, support):
    """Every output except 'full' is a diagnostic counterfactual, never an inference algorithm."""
    if support.shape != x.shape or not torch.is_floating_point(x) or support.dtype != torch.bool:
        raise ValueError("Wrong support")
    e, d = clean-x, z-x
    t, u = split(x, z, clean)
    norm = e.square().flatten(1).sum(1)
    if (norm < 1e-8).any():
        raise ValueError("Use only nonzero perturbations for projection diagnostics")
    coefficient = (d*e).flatten(1).sum(1)/norm
    projected = coefficient[:, None, None, None]*e
    near = F.max_pool2d(support.float(), 11, stride=1, padding=5).bool()
    shifted = near.roll((38, -40), (-2, -1))
    candidates = dict(full=z, toward=x+t, remainder=x+u, scalar=x+projected,
                      ortho=x+d-projected, inside=torch.where(near, z, x), outside=torch.where(near, x, z),
                      translated=torch.where(shifted, z, x))
    def rms(delta):
        return delta.square().flatten(1).mean(1).sqrt()*255
    diagnostics = dict(coefficient=coefficient, useful=rms(t), rest=rms(u), ortho=rms(d-projected),
                       inside_energy=(near*d.square()).flatten(1).sum(1)/d.square().flatten(1).sum(1).clamp_min(1e-8),
                       toward_fraction=(t.abs()>1e-8).float().flatten(1).mean(1),
                       overshot_fraction=((t.abs()>1e-8) & (u.abs()>1e-8)).float().flatten(1).mean(1))
    return {k: v.clamp(0, 1) for k, v in candidates.items()}, diagnostics
