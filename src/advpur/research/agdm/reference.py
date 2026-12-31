"""Label-free estimates of the stability of the auxiliary reference."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch.nn import functional as F


class Observation(NamedTuple):
    prob: torch.Tensor
    feature: torch.Tensor
    entropy: torch.Tensor
    variance: torch.Tensor
    consistency: torch.Tensor

    def reliability(self, mode, temperature):
        e, v = temperature["entropy"], temperature["variance"]
        if e <= 0 or v <= 0:
            raise ValueError("Positive temperatures required")
        if mode == "fixed":
            return torch.ones_like(self.entropy)
        if mode == "maxp":
            return self.prob.max(1).values
        if mode not in ("entropy", "variance", "joint"):
            raise ValueError(f"Unknown reliability rule {mode}")
        h_term = 0 if mode == "variance" else self.entropy/e
        v_term = 0 if mode == "entropy" else self.variance/v
        return torch.exp(-h_term-v_term)


def read(net, image):
    """Exactly one normalization. Return the pre-FC vector and original logits."""
    m = net.backbone
    h = m.maxpool(m.relu(m.bn1(m.conv1(net.normalize(image)))))
    h = m.layer4(m.layer3(m.layer2(m.layer1(h))))
    h = m.avgpool(h).flatten(1)
    return m.fc(h), h


def aggregate(prob, feature):
    """Inputs are K x B x D. Variance is the trace of the population covariance."""
    p = prob.mean(0)
    h = feature.mean(0)
    entropy = -(p*p.clamp_min(1.e-12).log()).sum(1)
    variance = (prob-p).square().sum(2).mean(0)
    unit = F.normalize(feature, dim=-1)
    k = len(unit)
    if k > 1:
        similarity = (unit.sum(0).square().sum(1)-unit.square().sum((0, 2)))/(k*(k-1))
    else:
        similarity = torch.ones_like(variance)
    return Observation(p, h, entropy, variance, similarity.clamp(-1, 1))


def gaussian(shape, seed, like):
    g = torch.Generator(device=like.device).manual_seed(int(seed))
    return torch.randn(shape, generator=g, dtype=like.dtype, device=like.device)


def observe(net, x, settings, seed, *, multi=True):
    if net.training:
        raise ValueError("Use a frozen eval-mode reference network")
    k = settings["count"] if multi else 1
    if multi:
        noise = gaussian((k, *x.shape), seed, x)
        views = (x.unsqueeze(0) + settings["noise_std"]*noise).clamp(0, 1)
        inputs = views.flatten(0, 1)
    else:
        inputs = x
    logits, h = read(net, inputs)
    return aggregate(logits.softmax(1).view(k, len(x), -1), h.view(k, len(x), -1))
