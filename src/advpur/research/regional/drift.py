"""Predict relative feature changes from a single MSTAR observation."""

import torch
from torch import nn
from torch.nn import functional as F

from .routing import allocate, relative, resize


def stages(clf, x):
    net = clf.backbone
    z = net.maxpool(net.relu(net.bn1(net.conv1(clf.normalize(x)))))
    out = []
    for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
        z = layer(z)
        out.append(z)
    return out


def relative_error(v, u):
    if v.shape != u.shape:
        raise ValueError("Expected aligned features")
    return (v - u).norm(dim=1, keepdim=True) / (
        v.norm(dim=1, keepdim=True) + u.norm(dim=1, keepdim=True) + 1e-6
    )


def average16(maps):
    return torch.stack([resize(v, (16, 16)) for v in maps]).mean(0)


def observed_attention(features):
    return torch.stack(
        [relative(resize(v.norm(dim=1, keepdim=True), (16, 16))) for v in features]
    ).mean(0)


def as_rows(x):
    return x.movedim(1, -1).reshape(-1, x.shape[1])


def normalize(v):
    mag = v.norm(dim=1, keepdim=True)
    return torch.cat([v / mag.clamp_min(1e-6), mag.log1p()], 1)


class Moments:
    """Accumulate uncentered sufficient statistics without retaining individual chips."""

    def __init__(self, channels, device):
        k = channels + 1
        self.count = 0
        self.x = torch.zeros(k, device=device, dtype=torch.float64)
        self.y = torch.zeros_like(self.x)
        self.xx = self.x.new_zeros((k, k))
        self.xy = torch.zeros_like(self.xx)

    @torch.no_grad()
    def add(self, obs, truth):
        if obs.shape != truth.shape:
            raise ValueError("Expected paired features")
        x = as_rows(normalize(obs))
        d = relative_error(obs, truth)
        y = as_rows(torch.cat([F.normalize(truth, dim=1, eps=1e-6), d], 1))
        self.count += len(x)
        self.x += x.sum(0, dtype=torch.float64)
        self.y += y.sum(0, dtype=torch.float64)
        self.xx += x.T @ x
        self.xy += x.T @ y

    def solve(self, ridge):
        if ridge <= 0 or not self.count:
            raise ValueError("Need observations and positive regularization")
        mx = self.x / self.count
        my = self.y / self.count
        cov = self.xx / self.count - torch.outer(mx, mx)
        cross = self.xy / self.count - torch.outer(mx, my)
        scale = cov.diagonal().clamp_min(1e-8).sqrt()
        cov = cov / torch.outer(scale, scale)
        cov = (cov + cov.T) * 0.5
        # Constant channels are allowed. Regularize them along with the active ones.
        lam = ridge * cov.diagonal().mean().clamp_min(1e-3)
        cov.diagonal().add_(lam)
        eye = torch.eye(len(mx), device=mx.device, dtype=mx.dtype)
        inv = torch.cholesky_solve(eye, torch.linalg.cholesky(cov))
        weight = inv @ (cross / scale[:, None])
        return {
            k: v.float().cpu()
            for k, v in zip(
                ("mx", "my", "scale", "weight", "inverse"),
                (mx, my, scale, weight, inv),
                strict=True,
            )
        }


class DriftHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        k = channels + 1
        for name in ("mx", "scale", "my", "clean_mx", "clean_scale"):
            self.register_buffer(name, torch.ones(k))
        for name in ("weight", "inverse"):
            self.register_buffer(name, torch.eye(k))

    def fit(self, mixed, clean, ridge):
        params = mixed.solve(ridge)
        natural = clean.solve(ridge)
        params.update(
            clean_mx=natural["mx"],
            clean_scale=natural["scale"],
            inverse=natural["inverse"],
        )
        self.load_state_dict(params)
        if not all(v.isfinite().all() for v in self.buffers()):
            raise ValueError("Invalid sufficient statistics")

    def forward(self, v):
        x = normalize(v).movedim(1, -1)
        pred = ((x - self.mx) / self.scale) @ self.weight + self.my
        natural = (x - self.clean_mx) / self.clean_scale
        dist = ((natural @ self.inverse) * natural).mean(-1).clamp_min(1e-8).sqrt()
        clean = F.normalize(pred[..., :-1], dim=-1, eps=1e-6)
        return {
            "direct": pred[..., -1].unsqueeze(1).clamp(0, 1),
            "distance": (clean - x[..., :-1]).norm(dim=-1).unsqueeze(1) / 2,
            "anomaly": dist.unsqueeze(1),
        }


class FeatureDrift(nn.Module):
    """No labels, clean activations or other samples required for inference."""

    def __init__(self, channels=(64, 128, 256, 512)):
        super().__init__()
        self.heads = nn.ModuleList(DriftHead(c) for c in channels)

    def forward(self, features):
        values = [head(x) for head, x in zip(self.heads, features, strict=True)]
        return {k: average16([v[k] for v in values]) for k in values[0]}


def drift_layouts(h, a, scatter):
    if h.shape != a.shape or h.shape[0] != scatter.shape[0]:
        raise ValueError("Unexpected local evidence shape")
    size = scatter.shape[-2:]
    raw = relative(a)
    offset = tuple(s // 2 for s in a.shape[-2:])
    wrong = raw.roll(offset, (-2, -1))
    joint = h * (0.5 + raw)
    protect = resize(joint, size) * (1 - 0.65 * scatter * (1 - resize(raw, size)))
    result = {
        "drift": raw,
        "drift_shift": wrong,
        "joint_drift": joint,
        "joint_shift": h * (0.5 + wrong),
        "joint_guard": protect,
    }
    # Shifting the final field preserves all quantiles, even at interpolation borders.
    fields = {k: allocate(v, size) for k, v in result.items()}
    fields["drift_shift"] = fields["drift"].roll(tuple(m // 2 for m in size), (-2, -1))
    return fields
