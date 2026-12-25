"""One-pass clean reference and optional image readout. No test-time templates or location metadata."""
import torch
from torch import nn

from .. import trajectory_reference as tr
from .. import trajectory_schedule as schedule
from ..layer_guidance import steer
from .ablation import estimate
from .feedback import initial
from .regression import flat, select


class OrdinaryReadout(nn.Module):
    """Single trained MLP plus the fixed training statistics, without its auxiliary heads."""

    def __init__(self, encoder, head, mean, scale, output_center, output_scale, layers="4"):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.layers = layers
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale.clamp_min(1e-5))
        self.register_buffer("output_center", output_center)
        self.register_buffer("output_scale", output_scale)

    def forward(self, stats):
        z = (flat(stats, self.layers)-self.mean)/self.scale
        return self.head(self.encoder(z))*self.output_scale+self.output_center


class KernelReadout(nn.Module):
    def __init__(self, kernel, layers="123"):
        super().__init__()
        self.kernel = kernel
        self.layers = layers

    def forward(self, stats):
        return self.kernel(select(stats, self.layers))


def guide_from_reference(purifier, classifier, images, noise, target, plan="B3"):
    """B3/B4/B5 edit the predicted clean image before the corresponding DDIM update."""
    if plan not in ("B3", "B4", "B5"):
        raise ValueError("Expected fixed-reference guidance")
    levels = schedule.weights(plan)
    step = 0

    def intervene(v):
        nonlocal step
        amount = levels[step]
        step += 1
        if not amount:
            return v
        candidate = ((v+1)*.5).clamp(0, 1)
        guided = steer(classifier, candidate.clone(), target, images.new_ones(len(images)), amount)
        return guided*2-1

    state = initial(purifier, images, noise)
    output = purifier._reverse(state, denoised_fn=intervene)
    if step != len(levels):
        raise ValueError("Unexpected number of DDIM estimates")
    return ((output+1)*.5).clamp(0, 1)


class FirstObservation(nn.Module):
    """Explicit Gaussian draws enable paired evaluation, including gradient checks."""

    def __init__(self, purifier, classifier, reader, actual=100, condition=180):
        super().__init__()
        self.purifier = purifier
        self.classifier = classifier
        self.reader = reader
        self.actual = actual
        self.condition = condition

    def reference(self, images, noise):
        first = estimate(self.purifier.process, self.purifier.noise_model, images, noise, self.actual, self.condition)
        return self.reader(tr.responses(self.classifier, first)[0])

    def forward(self, images, noise=None):
        noise = torch.randn_like(images) if noise is None else noise
        return self.classifier.backbone.fc(self.reference(images, noise))

    def purify(self, images, noise=None, plan="B3"):
        noise = torch.randn_like(images) if noise is None else noise
        target = self.reference(images, noise)
        return guide_from_reference(self.purifier, self.classifier, images, noise, target, plan)
