"""Exploratory controls for the first estimate. No training or classification gradients."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from . import first_geometry as fg

SECOND_SEED = 92131
STAGES = ("raw", "blur1", "blur2", "noise100", "matched100", "ddim01", "weak", "first")


def blur(x, width):
    """Gaussian standard deviation in pixels, reflect padding, radius 3 sigma."""
    radius = 3*width
    t = torch.arange(-radius, radius+1, dtype=x.dtype, device=x.device)
    w = (-.5*(t/width).square()).softmax(0)
    padded = F.pad(x, (radius,)*4, mode="reflect")
    return F.conv2d(padded, torch.outer(w, w)[None, None]).clamp(0, 1)


def views(pur, x, z):
    out = fg.observe(pur, x, z, trajectory=False)
    out.update(blur1=blur(x, 1), blur2=blur(x, 2))
    for level, tag in ((100, "matched100"), (180, "ddim01")):
        out[tag] = fg.estimate(pur.process, pur.noise_model, x, z, level, level)
    return out


def identity_hits(gallery, queries, labels):
    """Within-class top-1 Euclidean search. Ties for the minimum are not credited."""
    if (queries.shape != gallery.shape or gallery.ndim != 2 or gallery.shape[0] != len(labels)
            or not torch.isfinite(gallery).all() or not torch.isfinite(queries).all()):
        raise ValueError("Invalid or unpaired instance descriptors")
    distances = torch.cdist(queries.double(), gallery.double())
    peers = (labels[:, None] == labels[None, :]).fill_diagonal_(False)
    if not peers.any(1).all():
        raise ValueError("No same-class alternatives")
    return distances.diagonal() < distances.masked_fill(~peers, torch.inf).min(1).values


def remove_bias(clean, attacked, normal_view, attacked_view):
    """Offline oracle. Retain only the treatment difference, changing sign or direction."""
    if not (clean.shape == attacked.shape == normal_view.shape == attacked_view.shape):
        raise ValueError("Unpaired images")
    delta, response = attacked-clean, attacked_view-normal_view
    length = delta.flatten(1).norm(dim=1)
    if length.min() <= 0:
        raise ValueError("Missing input difference")
    ratio = response.flatten(1).norm(dim=1)/length
    same_length = delta*ratio.view(-1, 1, 1, 1)
    return {k: (clean+d).clamp(0, 1) for k, d in (
        ("response", response), ("negated", -response),
        ("original_direction", same_length), ("opposite_direction", -same_length))}


def common_margins(logits, labels):
    """Use the identical clean-correct intersection in every condition."""
    details = {k: fg.pressure(a, b, labels) for k, (a, b) in logits.items()}
    common = torch.stack([ok for ok, _ in details.values()]).all(0)
    if not common.any():
        raise ValueError("Empty common margin set")
    rows = []
    for stage, (ok, ratio) in details.items():
        selected = ratio[common[ok]]
        rows.append(dict(stage=stage, n=len(selected), crossed=int((selected >= 1).sum()),
                         median_fraction=float(selected.quantile(.5))))
    return rows
