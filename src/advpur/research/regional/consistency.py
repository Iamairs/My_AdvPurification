"""Single-observation confidence and transform consistency for global restoration."""

import torch
from torch import nn
from torch.nn import functional as F

from .spatial import average

CANDIDATES = ("texture", "confidence", "detail", "single", "two")
CALLS = {"texture": 0, "confidence": 1, "detail": 3, "single": 7, "two": 8}


def transformed(x, strength=0.12):
    if not 0 < strength < 1:
        raise ValueError("Expected a fractional high-pass change")
    high = x - average(x, 5)
    detail = torch.stack([(x + sign * strength * high).clamp(0, 1) for sign in (1, -1)])
    padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
    moved = torch.stack(
        [
            padded[..., 2:, 1:-1],
            padded[..., :-2, 1:-1],
            padded[..., 1:-1, 2:],
            padded[..., 1:-1, :-2],
        ]
    )
    return detail, moved


def confidence(logits):
    p = logits.softmax(-1)
    top = logits.topk(2, dim=-1).values
    return torch.stack(
        (
            top[..., 0] - top[..., 1],
            1 - p.amax(-1),
            -(p * F.log_softmax(logits, -1)).sum(-1),
        ),
        -1,
    )


def contrast(original, others):
    """Symmetric continuous comparisons. 'others' indexes benign views first."""
    p = (original * 0.5).softmax(-1).unsqueeze(0)
    q = (others * 0.5).softmax(-1)
    m = 0.5 * (p + q)

    def kl(a, b):
        return (a * (a.clamp_min(1e-12).log() - b.clamp_min(1e-12).log())).sum(-1)

    js = 0.5 * (kl(p, m) + kl(q, m))
    error = (p - q).square().sum(-1)
    a = original - original.mean(-1, keepdim=True)
    b = others - others.mean(-1, keepdim=True)
    angular = 1 - F.cosine_similarity(a.unsqueeze(0), b, dim=-1)
    return torch.stack(
        [
            js.mean(0),
            error.mean(0),
            angular.mean(0),
            confidence(others)[..., 0].mean(0),
        ],
        -1,
    )


def feature_blocks(texture, logits, second, detail, moved):
    return [
        texture.reshape(-1, 1),
        confidence(logits),
        contrast(logits, detail),
        contrast(logits, moved),
        contrast(logits, second.unsqueeze(0)),
    ]


def features_for(blocks, name):
    return torch.cat(blocks[: CANDIDATES.index(name) + 1], 1)


def calibrate(logit, gate, target):
    if gate.numel() != logit.numel() or not 0 < target < float((1 - gate).mean()):
        raise ValueError("Infeasible calibration budget")
    lo, hi = -100.0, 100.0
    for _ in range(58):
        mid = (lo + hi) / 2
        frac = ((1 - gate.flatten()) * (logit.flatten() + mid).sigmoid()).mean()
        if frac < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def fit(x, y, clean, penalty=0.005, fraction=0.04):
    """Training only. A clean subset sets the mean extra restoration budget."""
    x = x.double()
    y = y.double().flatten()
    if (
        len(y) != len(x)
        or not torch.isfinite(x).all()
        or not clean.any()
        or penalty <= 0
    ):
        raise ValueError("Invalid fit data")
    mean = x.mean(0)
    scale = x.std(0, correction=0).clamp_min(1e-5)
    standardized = (x - mean) / scale
    theta = torch.zeros(
        x.size(1) + 1, device=x.device, dtype=torch.float64, requires_grad=True
    )
    optim = torch.optim.LBFGS(
        [theta],
        max_iter=140,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
    )

    def closure():
        optim.zero_grad()
        pred = standardized @ theta[:-1] + theta[-1]
        loss = (
            F.binary_cross_entropy_with_logits(pred, y)
            + 0.5 * penalty * theta[:-1].square().sum()
        )
        loss.backward()
        return loss

    optim.step(closure)
    theta = theta.detach()
    extra = standardized[clean] @ theta[:-1] + theta[-1]
    shift = calibrate(extra, x[clean, 0].sigmoid(), fraction)
    result = {
        "mean": mean,
        "scale": scale,
        "theta": theta,
        "shift": torch.tensor(shift, dtype=torch.float64),
    }
    if not all(v.isfinite().all() for v in result.values()):
        raise ValueError("Invalid logistic fit")
    return {k: v.float().cpu() for k, v in result.items()}


def response(x, mean, scale, theta, shift):
    score = ((x - mean) / scale) @ theta[:-1] + theta[-1]
    raw = x[:, 0].sigmoid()
    residual = (score + shift).sigmoid()
    return raw + (1 - raw) * residual, score


class ConsistencyGate(nn.Module):
    def __init__(self, name, params, strength=0.12):
        super().__init__()
        if name not in CANDIDATES:
            raise ValueError("Unknown consistency features")
        self.name = name
        self.strength = strength
        for key in ("mean", "scale", "theta", "shift"):
            self.register_buffer(key, params[key])

    def forward(self, x, texture, clf=None, reference=None):
        t = texture(x)[0].reshape(-1, 1)
        values = [t]
        calls = CALLS[self.name]
        if calls:
            logits = clf(x)
            values.append(confidence(logits))
        if calls >= 3:
            details, moved = transformed(x, self.strength)
            values.append(contrast(logits, torch.stack([clf(v) for v in details])))
        if calls >= 7:
            values.append(contrast(logits, torch.stack([clf(v) for v in moved])))
        if self.name == "two":
            if reference is None:
                raise ValueError("Cross-model evidence requires a second classifier")
            values.append(contrast(logits, reference(x).unsqueeze(0)))
        adjusted, _ = response(
            torch.cat(values, 1), self.mean, self.scale, self.theta, self.shift
        )
        return adjusted.view(-1, 1, 1, 1)
