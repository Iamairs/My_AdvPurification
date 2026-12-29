"""Feature-level joint-embedding ablation, not an implementation of image JEPA."""
import copy

import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(width, 512), nn.LayerNorm(512), nn.GELU(),
                         nn.Linear(512, 256), nn.LayerNorm(256))


class Regression(nn.Module):
    """Common backbone and feature readout; the optional target branch is training-only."""

    def __init__(self, width, output=512):
        super().__init__()
        self.encoder = Encoder(width)
        self.head = nn.Linear(256, output)
        self.predictor = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 256))
        self.teacher = copy.deepcopy(self.encoder).requires_grad_(False)

    @torch.no_grad()
    def update_teacher(self, decay):
        for target, online in zip(self.teacher.parameters(), self.encoder.parameters()):
            target.lerp_(online, 1-decay)

    def forward(self, x):
        return self.head(self.encoder(x))

    def loss(self, x, clean_stats, deep, mode):
        if mode not in ("mlp", "masked", "online", "ema", "joint_only"):
            raise ValueError(mode)
        context = self.encoder(F.dropout(x, p=.25, training=mode != "mlp"))
        main = F.mse_loss(self.head(context), deep)
        if mode in ("mlp", "masked"):
            return main
        with torch.no_grad():
            target = self.encoder(clean_stats) if mode == "online" else self.teacher(clean_stats)
        aux = (1-F.cosine_similarity(self.predictor(context), target)).mean()
        return aux if mode == "joint_only" else main + .25*aux


def standardize(training, x):
    return (x-training.mean(0)) / training.std(0, unbiased=False).clamp_min(1e-5)


def effective_rank(z):
    """Entropy-based effective rank of centered embedding covariance."""
    singular = torch.linalg.svdvals((z-z.mean(0)).double())
    power = singular.square()
    p = power / power.sum().clamp_min(1e-15)
    return float((-(p*p.clamp_min(1e-15).log()).sum()).exp())
