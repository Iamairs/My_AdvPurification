"""One frozen U-Net serving both the semantic observation and the DDIM-20 chain."""
import torch

from .. import trajectory_reference as tr
from ..layer_guidance import refine
from ..reference_mechanism.ablation import estimate
from ..reference_mechanism.conditioned import FirstObservation
from ..reference_mechanism.feedback import initial


class SharedRestore(FirstObservation):
    """Reuse self.purifier for all noise estimates. No independent generator or copy."""

    def observe(self, x, noise):
        u = estimate(self.purifier.process, self.purifier.noise_model, x, noise, self.actual, self.condition)
        return u, self.reader(tr.responses(self.classifier, u)[0])

    def generate(self, x, noise):
        state = initial(self.purifier, x, noise)
        return ((self.purifier._reverse(state)+1)*.5).clamp(0, 1)

    def correct(self, base, target):
        return refine(self.classifier, base, target, base.new_ones(len(base)), steps=10, strength=.6)

    def forward(self, images, noise=None, *, paired=True):
        if noise is None:
            noise = torch.randn_like(images)
        target = self.reference(images, noise)
        if paired:
            target = (target+self.reference(images, -noise))*.5
        return self.correct(self.generate(images, noise), target)
