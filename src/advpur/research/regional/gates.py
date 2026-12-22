"""Global suspicion models fitted exclusively to training pairs."""

import torch
import torch.nn.functional as F
from torch import nn


def spectral_features(x):
    """Coarse spectral shape and absolute power. No quantization or class inputs."""
    if x.ndim != 4 or x.shape[1:] != (1, 128, 128):
        raise ValueError("Expected single-channel 128x128 chips")
    # A taper reduces the contribution of the artificial crop boundary.
    window = torch.hann_window(128, periodic=False, device=x.device, dtype=x.dtype)
    tapered = (x - x.mean((2, 3), keepdim=True)) * window[:, None] * window[None, :]
    spectrum = torch.fft.fft2(tapered, norm="ortho").abs().square()
    # Fold both signs, then average into 8 x 8 bands.
    indices = (-torch.arange(128, device=x.device)) % 128
    folded = (spectrum + spectrum.index_select(2, indices)) * 0.5
    folded = (folded + folded.index_select(3, indices)) * 0.5
    bands = F.avg_pool2d(folded[:, :, 1:65, 1:65], 8).flatten(1)
    return (bands + 1e-10).log()


def fit_logistic(x, y, penalty=1e-3):
    """L2-penalized, class-balanced logistic regression on standardized features."""
    if x.ndim != 2 or y.shape != (len(x),) or not (y.min() == 0 and y.max() == 1):
        raise ValueError("Expected a design matrix and both binary classes")
    x = x.double()
    y = y.double()
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1e-6)
    z = (x - mean) / scale
    w = torch.zeros(x.shape[1] + 1, dtype=x.dtype, device=x.device, requires_grad=True)
    class_weight = torch.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    opt = torch.optim.LBFGS(
        [w], max_iter=200, tolerance_grad=1e-9, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        score = z @ w[:-1] + w[-1]
        loss = (
            F.binary_cross_entropy_with_logits(score, y, weight=class_weight)
            + penalty * w[:-1].square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    if not w.isfinite().all():
        raise ValueError("Nonfinite gate")
    return {"mean": mean.float(), "scale": scale.float(), "weight": w.detach().float()}


class Gate(nn.Module):
    """Continuous score from the training-calibrated raw A or spectral features."""

    def __init__(self, mean, scale, weight):
        super().__init__()
        for key, tensor in (("mean", mean), ("scale", scale), ("weight", weight)):
            self.register_buffer(key, tensor)

    def forward(self, features):
        score = ((features - self.mean) / self.scale) @ self.weight[:-1] + self.weight[
            -1
        ]
        return score.sigmoid().view(-1, 1, 1, 1)


class GateBank(nn.Module):
    """Compare old gate to recalibrated A, spectrum, and both from a single input."""

    def __init__(self, restorer, params, bounds):
        super().__init__()
        self.restorer = restorer
        self.fits = nn.ModuleDict({k: Gate(**v) for k, v in params.items()})
        self.register_buffer("bounds", bounds)

    def forward(self, x):
        a = self.restorer(x)[1].mean((-1, -2))
        spectrum = spectral_features(x)
        return self.predict(a, spectrum)

    def predict(self, a, spectrum):
        low, high = self.bounds.unbind()
        old = torch.sigmoid(6 * (a - (low + high) / 2) / (high - low)).view(-1, 1, 1, 1)
        return {
            "old": old,
            "a": self.fits["a"](a),
            "spectrum": self.fits["spectrum"](spectrum),
            "both": self.fits["both"](torch.cat([a, spectrum], dim=1)),
        }


class LocalSuspicion(nn.Module):
    """Estimate local contamination from texture, without class or position inputs."""

    def __init__(self):
        super().__init__()
        layers = [nn.PixelUnshuffle(2), nn.Conv2d(8, 32, 3, padding=1), nn.SiLU()]
        for d in [1, 2, 1, 2]:
            layers.extend([nn.Conv2d(32, 32, 3, padding=d, dilation=d), nn.SiLU()])
        layers.extend([nn.AvgPool2d(4), nn.Conv2d(32, 1, 1)])
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        # Normalize brightness and local contrast, but keep absolute high-pass energy.
        local = F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)
        high = x - local
        rms = (
            F.avg_pool2d(high.square(), 7, 1, 3, count_include_pad=False) + 0.0001
        ).sqrt()
        return self.layers(torch.cat([high * 8, high / rms], 1))


def calibrate(benign, weak):
    """Midpoint of two training tails with a minimum sigmoid width."""
    low = benign.quantile(0.995)
    high = weak.quantile(0.05)
    width = ((high - low) / 8).clamp_min(0.015)
    return torch.stack([(low + high) / 2, width])


def calibrated(score, params):
    return torch.sigmoid((score - params[0]) / params[1])


class TextureGate(nn.Module):
    """Predict a chip-level score by accumulating locally normalized evidence."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(8, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 1, 1),
        )

    def forward(self, x):
        # Spatially local normalization removes first-order brightness/gain changes.
        mean = F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)
        high = x - mean
        local = (
            F.avg_pool2d(high.square(), 9, 1, 4, count_include_pad=False) + 1e-4
        ).sqrt()
        global_rms = (high.square().mean((2, 3), keepdim=True) + 1e-4).sqrt()
        evidence = self.body(torch.cat((high / local, high / global_rms), 1))
        return evidence.mean((2, 3), keepdim=True), evidence
