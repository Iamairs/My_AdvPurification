"""Equal-magnitude controls used for diagnostics and optional training supervision."""

import torch
from torch.nn import functional as F


def margin(logits, labels):
    if logits.ndim != 2 or logits.size(0) != len(labels) or logits.size(1) < 2:
        raise ValueError("One class-score vector per target required")
    own = logits.gather(1, labels[:, None]).squeeze(1)
    rest = logits.scatter(1, labels[:, None], -torch.inf).amax(1)
    return own - rest


@torch.no_grad()
def controls(clean, output, rng, *, symmetric=False):
    """Two independent pixelwise draws. Ineligible pixels keep the actual sign."""
    r = output - clean
    if symmetric:
        cap = torch.minimum(clean, 1 - clean)
        r = r.sign() * torch.minimum(r.abs(), cap)
        output = (clean + r).clamp(0, 1)
    reverse = clean - r
    valid = (reverse >= 0) & (reverse <= 1)
    if symmetric:
        reverse, valid = reverse.clamp(0, 1), torch.ones_like(valid)
    energy = r.flatten(1).square().sum(1)
    eligible = (r.square() * valid).flatten(1).sum(1) / energy.clamp_min(1e-20)
    flip = torch.rand((2, *r.shape), device=r.device, generator=rng) < 0.5
    return torch.where(flip & valid, reverse, output), eligible


def threshold(clean_margin, control_margins):
    return torch.minimum(clean_margin, torch.maximum(0.1 * clean_margin, control_margins.mean(0))).detach()


def loss(reader, output, clean, labels, m_clean, m0, kind, weight, rng, fixed_fraction=0.1):
    image = (output - clean).flatten(1).square().mean(1) / (8 / 255) ** 2
    extra = {}
    if kind == "reconstruction":
        return image.mean(), extra
    logits = reader(output)
    correct = m_clean > 0
    if kind == "ce":
        cost = F.cross_entropy(logits, labels, reduction="none")
    elif kind in ("fixed", "dynamic", "floor", "upper"):
        target = fixed_fraction * m0
        if kind == "floor":
            target = fixed_fraction * m_clean
        if kind == "upper":
            target = m_clean
        if kind == "dynamic":
            with torch.no_grad():
                c, eligible = controls(clean, output, rng)
                cm = margin(reader(c.flatten(0, 1)), labels.repeat(2)).view(2, -1)
                target = threshold(m_clean, cm)
                extra = dict(eligible=eligible, control_correct=(cm > 0).float().mean(0),
                             lower=(target <= 0.1 * m_clean).float(), upper=(target >= m_clean).float())
        cost = (target - margin(logits, labels)).relu() / m0.clamp_min(1e-6)
    else:
        raise ValueError(f"Unknown objective {kind}")
    return (image + weight * torch.where(correct, cost, 0.0)).mean(), extra
