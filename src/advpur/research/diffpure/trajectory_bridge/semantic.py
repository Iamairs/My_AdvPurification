"""Tolerance is estimated only from held-out clean images. No query labels."""
from __future__ import annotations

import hashlib
import torch
from torch import nn

from .path import Schedule, reverse
from ..layer_guidance import refine
from ..shared_restore.cues import early


def calibration_indices(ids, labels, per_class=16, seed=28170):
    if len(set(ids)) != len(ids) or len(labels) != len(ids) or per_class < 1:
        raise ValueError("Unique, labeled calibration candidates required")
    if not all(name.startswith("val/") for name in ids):
        raise ValueError("Only development images can calibrate the tolerance")
    selected = set()
    for label in sorted(set(labels)):
        group = [i for i, y in enumerate(labels) if y == label]
        group.sort(key=lambda i: hashlib.sha256(f"{seed}/{ids[i]}".encode()).digest())
        if len(group) <= per_class:
            raise ValueError("No validation images left in a class")
        selected.update(group[:per_class])
    return sorted(selected), sorted(set(range(len(ids)))-selected)


def center(scores):
    return scores-scores.mean(-1, keepdim=True)


def difference(scores, reference):
    if scores.ndim not in (2, 3) or reference.ndim != 2 or scores.shape[0] != len(reference):
        raise ValueError("Expected N x [time x] classes and N x classes")
    if scores.shape[-1] != reference.shape[-1] or reference.shape[-1] < 2:
        raise ValueError("Incompatible class scores")
    return center(scores)-(center(reference)[:, None] if scores.ndim == 3 else center(reference))


@torch.no_grad()
def calibrate(scores, reference, quantile):
    if not 0 <= quantile < 1 or len(reference) < 2:
        raise ValueError("Invalid calibration quantile or count")
    gaps = difference(scores, reference).abs()
    if not torch.isfinite(gaps).all():
        raise ValueError("Nonfinite calibration scores")
    if quantile == 0:
        return torch.zeros_like(gaps[0])
    return torch.quantile(gaps, quantile, dim=0)


def penalty(scores, reference, tolerance):
    if scores.ndim != 2 or tolerance.shape != scores.shape[1:]:
        raise ValueError("One tolerance per class for this time is required")
    return (difference(scores, reference).abs()-tolerance).relu().square().sum(1)


def steer(classifier, image, reference, tolerance, *, steps=10, strength=.6):
    """Take bounded steps on the excess centered logit error, retaining the outer graph."""
    if steps < 1 or strength < 0:
        raise ValueError("Invalid correction schedule")
    outer = torch.is_grad_enabled()
    z = image
    for _ in range(steps):
        with torch.enable_grad():
            # dL/dstate is partial, even if both state and reference depend on the input.
            state = z.clone() if z.requires_grad else z.detach().requires_grad_()
            loss = penalty(classifier(state), reference, tolerance).sum()
            g = torch.autograd.grad(loss, state, create_graph=outer)[0]
            scale = (g.square().mean((1, 2, 3), keepdim=True)+1e-14).sqrt()
            z = (state-(strength/255)*torch.tanh(g/scale)).clamp(0, 1)
        if not outer:
            z = z.detach()
    return z


def endpoint(classifier, image, vector, style, tau=None, strength=.6):
    if style == "none":
        return image
    if style == "feature":
        return refine(classifier, image, vector, image.new_ones(len(image)), steps=10, strength=strength)
    if style != "semantic" or tau is None:
        raise ValueError("Expected a calibrated semantic constraint")
    return steer(classifier, image, classifier.backbone.fc(vector), tau, strength=strength)


def late(classifier, vector, thresholds, strength):
    if thresholds.ndim != 2 or len(thresholds) != 20:
        raise ValueError("A tolerance vector is required for each of the 20 DDIM estimates")
    scores = classifier.backbone.fc(vector)

    def adjust(k, estimate):
        if k >= 10:
            return steer(classifier, estimate, scores, thresholds[k], steps=1, strength=strength)
        return None

    return adjust


class TrajectoryBridge(nn.Module):
    """Public differentiable purifier. One U-Net, separate Gaussian fields, no clean input."""

    def __init__(self, shared, level, style, thresholds=None, strength=.6, paired=True):
        super().__init__()
        if style not in ("feature", "none", "semantic", "late"):
            raise ValueError("Unknown guidance")
        if style in ("semantic", "late"):
            if (thresholds is None or thresholds.ndim != 2 or len(thresholds) != 20
                    or not torch.isfinite(thresholds).all() or (thresholds < 0).any()):
                raise ValueError("Invalid calibration table")
        self.shared, self.schedule = shared, Schedule(shared.purifier.process, level)
        self.style, self.strength, self.paired = style, strength, paired
        self.register_buffer("thresholds", thresholds)

    def forward(self, image, field=None, reference_field=None):
        field = torch.randn_like(image) if field is None else field
        reference_field = torch.randn_like(image) if reference_field is None else reference_field
        classifier = self.shared.classifier
        vector = None if self.style == "none" else early(self.shared, image, reference_field)[1]
        guide = late(classifier, vector, self.thresholds, self.strength) if self.style == "late" else None
        restored = reverse(self.shared.purifier.noise_model, self.schedule, image, field,
                           paired=self.paired, adjust=guide)
        if guide is not None:
            return restored
        tau = self.thresholds[-1] if self.thresholds is not None else None
        return endpoint(classifier, restored, vector, self.style, tau, self.strength)
