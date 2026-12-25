"""Use a separate, frozen first-observation network without changing the DDIM generator."""
import torch
from torch import nn

from .fixed_correction import correct_image


class SeparateObservation(nn.Module):
    """The observer estimates a reference. Only the original purifier generates the image."""

    def __init__(self, observer, generator):
        super().__init__()
        if observer.purifier is generator:
            raise ValueError("Supply the independent native image generator")
        self.observer = observer
        self.purifier = generator

    @property
    def classifier(self):
        return self.observer.classifier

    def reference(self, images, noise):
        return self.observer.reference(images, noise)

    def forward(self, images, noise=None, *, paired=False):
        if noise is None:
            noise = torch.randn_like(images)
        return correct_image(self, images, noise, source="endpoint", second_noise=-noise if paired else None)
