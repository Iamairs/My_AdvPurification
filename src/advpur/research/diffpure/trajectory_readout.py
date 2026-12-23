"""Clean-only regression from full-field responses to the frozen network's deep features."""
import torch
from torch import nn
from torch.nn import functional as F

from .trajectory_reference import blocks as layer_blocks, responses


class SemanticReference(nn.Module):
    """Kernel ridge regression on [batch, observation, channel] tensors.

    Each layer/time block is standardized separately and has equal norm.
    No class labels, location, pose, or external teacher enter the fit.
    """

    def __init__(self, blocks, target, ridge=0.1):
        super().__init__()
        if ridge <= 0 or target.ndim != 2 or not blocks:
            raise ValueError("Expected feature targets, nonempty observations and positive ridge")
        if any(b.ndim != 3 or len(b) != len(target) for b in blocks):
            raise ValueError("Mismatched training observations")
        self.count = len(blocks)
        with torch.no_grad():
            for i, block in enumerate(blocks):
                self.register_buffer(f"mean{i}", block.mean(0))
                self.register_buffer(f"scale{i}", block.std(0, unbiased=False).clamp_min(1e-5))
            self.register_buffer("center", target.mean(0))
            self.register_buffer("anchors", self.encode(blocks))
            kernel = self.kernel(self.anchors.double(), self.anchors.double())
            kernel.diagonal().add_(ridge)
            coeff = torch.cholesky_solve((target-self.center).double(), torch.linalg.cholesky(kernel))
            self.register_buffer("coeff", coeff.to(target))

    @staticmethod
    def kernel(a, b):
        # Equivalent to exp(-||a-b||^2/2) for unit vectors.
        return (a @ b.T - 1).exp()

    def encode(self, blocks):
        if len(blocks) != self.count:
            raise ValueError("Unexpected number of layers")
        parts = []
        for i, block in enumerate(blocks):
            mean = getattr(self, f"mean{i}")
            if block.shape[1:] != mean.shape:
                raise ValueError("Unexpected time or channel axis")
            diff = (block-mean) / getattr(self, f"scale{i}")
            parts.append(F.normalize(diff, dim=-1).flatten(1))
        return F.normalize(torch.cat(parts, dim=1), dim=-1)

    def forward(self, blocks):
        return self.center + self.kernel(self.encode(blocks), self.anchors) @ self.coeff


def agreement_radius(features, head):
    """Signed distance to the nearest competing linear decision boundary.

    The first feature supplies the candidate. A positive value holds for every
    point in the convex hull of all supplied features. This says nothing about
    the unknown clean feature lying inside that hull.
    """
    if features.ndim != 3 or head.out_features < 2:
        raise ValueError("Expected [batch, views, channels] and a multiclass head")
    logits = head(features)
    candidate = logits[:, 0].argmax(dim=-1)
    scores = logits.gather(2, candidate[:, None, None].expand(-1, logits.size(1), 1))
    norms = (head.weight[candidate, None] - head.weight).norm(dim=-1)
    distances = (scores-logits) / norms[:, None].clamp_min(1e-12)
    ignore = F.one_hot(candidate, head.out_features).bool()
    return distances.masked_fill(ignore[:, None], torch.inf).amin(dim=(1, 2))


def first_estimate(purifier, image, noise):
    """Reproduce only the first predicted clean image of the recorded DDIM."""
    if purifier.noise_steps != 180 or image.shape != noise.shape:
        raise ValueError("Expected index 179 and noise matching the input")
    t = torch.full((len(image),), 179, device=image.device, dtype=torch.long)
    state = purifier.process.q_sample(2*image-1, t, noise=noise)
    result = purifier.process.p_mean_variance(purifier.noise_model, state, t, clip_denoised=True)
    return ((result["pred_xstart"]+1)*0.5).clamp(0, 1)


class FirstStepReference(nn.Module):
    """Fit once from clean training pairs. The online path needs only a first estimate."""

    def __init__(self, first_stats, clean_deep):
        super().__init__()
        inputs = self.inputs(first_stats)
        self.joint = SemanticReference(inputs, clean_deep)
        self.separate = nn.ModuleList(SemanticReference([b], clean_deep) for b in inputs)

    @staticmethod
    def inputs(stats):
        return [v[:, None] for v in layer_blocks(stats)[:3]]

    def from_stats(self, stats, head):
        inputs = self.inputs(stats)
        target = self.joint(inputs)
        checks = [model([v]) for model, v in zip(self.separate, inputs)]
        radius = agreement_radius(torch.stack([target, *checks], 1), head)
        return target, radius

    def forward(self, classifier, estimate):
        stats, _ = responses(classifier, estimate)
        return self.from_stats(stats, classifier.backbone.fc)
