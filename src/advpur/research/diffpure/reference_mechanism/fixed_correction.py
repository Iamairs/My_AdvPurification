"""Image outputs when the estimated clean response is applied at a single location."""
import torch

from ..layer_guidance import refine
from .feedback import initial


def correct_image(predictor, images, noise=None, *, source):
    """Apply the registered 10 local updates to the input or the unguided DDIM endpoint.

    Both paths share a single first observation with fixed noise. The input path
    uses one noise-model call. The endpoint path adds the 20 DDIM calls. This
    function preserves outer derivatives in grad mode, including through the
    reference branch. Use torch.no_grad() for evaluation only.
    """
    if source not in ("input", "endpoint"):
        raise ValueError("Expected source='input' or source='endpoint'")
    if noise is None:
        noise = torch.randn_like(images)
    target = predictor.reference(images, noise)
    if source == "input":
        # A distinct node keeps the inner image gradient local. Both branches
        # still reach the original input when differentiating the whole map.
        start, step = images.clone(), 1.5
    else:
        purifier = predictor.purifier
        state = initial(purifier, images, noise)
        start = ((purifier._reverse(state)+1)*.5).clamp(0, 1)
        step = .6
    return refine(predictor.classifier, start, target, images.new_ones(len(images)), steps=10, strength=step)
