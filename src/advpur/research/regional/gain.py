"""Predict the effects of swapping strong and weak DDIM regions."""

import torch
import torch.nn.functional as F

from .routing import allocate, attention, regional_ddim, structure


def features(x, classifier, restorer):
    """Local predictors available from one observation, independent of true class."""
    att = attention(classifier, x)
    s = structure(x)
    a = restorer(x)[1]
    mean = F.avg_pool2d(x, 8)
    peak = F.max_pool2d(x, 8)
    axis = torch.linspace(-1, 1, 16, device=x.device, dtype=x.dtype)
    r2 = (axis[:, None].square() + axis.square()).expand_as(a)
    return torch.cat(
        [
            att,
            s,
            a,
            mean,
            peak,
            r2,
            att * s,
            att * a,
            s * a,
            att.square(),
            s.square(),
            a.square(),
        ],
        1,
    )


def contrast(features, mask):
    """Integrate the local score against a zero-mean allocation contrast."""
    return (features * mask).mean((-2, -1))


def fit_effects(train, ridge):
    """Fit both signed contrasts from either view using only training pairs."""
    if ridge <= 0:
        raise ValueError("Positive ridge required")
    x = train["features"]
    design = contrast(x, train["mask"][:, None]).flatten(0, 1).double()
    y = train["effects"].repeat_interleave(2, dim=0).double()
    scale = design.square().mean(0).sqrt().clamp_min(1e-8)
    design = design / scale
    penalty = torch.eye(design.size(1), dtype=design.dtype, device=design.device)
    coef = torch.linalg.solve(
        design.T @ design + len(y) * ridge * penalty, design.T @ y
    )
    # Calibrate a global suspicion gate between the two training tails.
    a = x[:, :, 2].mean((-2, -1))
    low = a[:, 0].quantile(0.95)
    high = a[:, 1].quantile(0.05)
    if high <= low:
        raise ValueError("Suspicion tails overlap, gate needs recalibration")
    return {
        "weights": (coef / scale[:, None]).T.float(),
        "bounds": torch.stack([low, high]),
    }


class GainRouter(torch.nn.Module):
    """Signed margin scores with no access to paired observations at inference."""

    def __init__(self, weights, bounds):
        super().__init__()
        self.register_buffer("weights", weights)
        self.register_buffer("bounds", bounds)

    def forward(self, f):
        b, c = F.conv2d(f, self.weights[:, :, None, None]).chunk(2, 1)
        a = f[:, 2:3].mean((-2, -1), keepdim=True)
        low, high = self.bounds.unbind()
        gate = torch.sigmoid(6 * (a - (high + low) / 2) / (high - low))
        return b, c, gate

    def allocations(self, f, size, beta):
        b, c, gate = self(f)
        net = allocate(b - beta * c, size)
        att = allocate(f[:, :1], size)
        return {
            "uniform": torch.zeros_like(net),
            "attention": att,
            "gated_attention": gate * att,
            "benefit": allocate(b, size),
            "gain": net,
            "gain_shift": net.roll((size[0] // 2, size[1] // 2), (-2, -1)),
        }


class GainPurifier(torch.nn.Module):
    """Differentiable single-view inference with an explicit DDIM noise draw."""

    def __init__(self, prior, classifier, restorer, router, beta, method="gain"):
        super().__init__()
        self.prior = prior
        self.classifier = classifier
        self.restorer = restorer
        self.router = router
        self.beta = beta
        self.method = method

    def forward(self, x, noise=None, return_maps=False):
        if x.ndim != 4 or x.shape[1:] != (1, 128, 128):
            raise ValueError("Expected matching MSTAR images and noise")
        noise = torch.randn_like(x) if noise is None else noise
        if noise.shape != x.shape:
            raise ValueError("Noise and image shapes differ")
        f = features(x, self.classifier, self.restorer)
        w = self.router.allocations(f, x.shape[-2:], self.beta)[self.method]
        z = regional_ddim(self.prior, x, noise, w)
        if return_maps:
            b, c, gate = self.router(f)
            return z, {"B": b, "C": c, "gate": gate, "T": 180 + 60 * w}
        return z
