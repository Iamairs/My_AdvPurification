"""One frozen U-Net for SAR descriptor prediction, optional linear readout and image restoration."""
from typing import NamedTuple

import torch
from torch import nn

from ....common.artifacts import file_hash
from ....common.config import resolve_path
from ....common.models.diffusion import build_diffusion
from .joint import JointDenoiser
from .refinement import correct


FORMAT = "mstar_single_restore_v1"


class Prediction(NamedTuple):
    image: torch.Tensor
    descriptor: torch.Tensor
    logits: torch.Tensor


class SingleRestore(nn.Module):
    """Inference has no training data, classifiers on images or access to target identity.

    The 512-to-10 linear projection was taken from the frozen training teacher.
    It reads the predicted descriptor only. Its logits never influence the image.
    """

    def __init__(self, denoiser, linear, classes, adjustment=None, *, source="self"):
        super().__init__()
        if (not denoiser.feedback or not isinstance(linear, nn.Linear)
                or linear.in_features != denoiser.center.numel() or linear.out_features != len(classes)
                or len(set(classes)) != len(classes)):
            raise ValueError("Incompatible descriptor dimensions or class names")
        self.denoiser = denoiser
        self.linear = linear
        self.classes = tuple(classes)
        if source not in ("self", "pair"):
            raise ValueError("Unregistered default condition")
        self.source = source
        self.adjustment = dict(adjustment or {})
        if set(self.adjustment)-{"gain", "detail", "size", "protect"}:
            raise ValueError("Unknown residual adjustment")

    def _outputs(self, x, noise, source):
        if (x.ndim != 4 or x.size(1) != 1 or x.dtype != torch.float32 or not len(x)
                or tuple(x.shape[2:]) != (self.denoiser.backbone.image_size,)*2):
            raise ValueError("Expected float32 single-channel SAR batch at the trained resolution")
        if source is None:
            source = self.source
        if source not in ("self", "pair", "single"):
            raise ValueError("Expected a trained low or high descriptor")
        if source == "self":
            # Low-time self-conditioning is deterministic, including when a field is supplied.
            proposal, descriptor = self.denoiser.estimate(x, source="self")
        else:
            if noise is None:
                noise = torch.randn_like(x)
            if noise.shape != x.shape or noise.device != x.device or noise.dtype != x.dtype:
                raise ValueError("Field must match the input")
            descriptor = self.denoiser.observe(x, noise)
            if source == "pair":
                descriptor = .5*(descriptor+self.denoiser.observe(x, -noise))
            proposal, _ = self.denoiser.estimate(x, descriptor)
        return correct(x, proposal, **self.adjustment), descriptor

    def forward(self, image, noise=None, *, source=None):
        """Return the registered grayscale output by default. No linear head is called."""
        return self._outputs(image, noise, source)[0]

    def predict(self, image, noise=None, *, source=None):
        """Return both outputs with no second pass for classification. Retain all input gradients."""
        restored, descriptor = self._outputs(image, noise, source)
        return Prediction(restored, descriptor, self.linear(descriptor))


def restore_model(path, *, sha256=None, device="cpu"):
    """Read one local exported checkpoint. No original classifier or diffusion file is required."""
    path = resolve_path(path)
    if sha256 is not None and file_hash(path) != sha256:
        raise ValueError("Different exported weights")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != FORMAT or ck.get("range") != [0, 1] or ck.get("domain") != "mstar_soc_sqrt_v3":
        raise ValueError("Expected a single-backbone MSTAR export")
    if ck.get("source") not in ("pair", "self"):
        raise ValueError("Unregistered deployment mode")
    cfg = ck["model"]
    if (cfg["image_size"] != 128 or cfg["in_channels"] != 1 or not cfg["learn_sigma"]
            or cfg["diffusion_steps"] != 1000 or len(ck["classes"]) != 10):
        raise ValueError("Different SAR configuration")
    with torch.random.fork_rng(devices=[]):
        backbone, process = build_diffusion(cfg)
        net = JointDenoiser(backbone, process, torch.zeros(512), torch.ones(()))
        bundle = SingleRestore(net, nn.Linear(512, 10), ck["classes"], ck["adjustment"], source=ck["source"])
    if (ck["times"] != [net.low, net.actual, net.high]
            or not torch.equal(net.alpha, ck["state"]["denoiser.alpha"])
            or not (ck["state"]["denoiser.scale"] > 0).item()):
        raise ValueError("Different schedule or descriptor normalization")
    bundle.load_state_dict(ck["state"], strict=True)
    if not all(torch.isfinite(t).all() for t in bundle.state_dict().values()):
        raise ValueError("Nonfinite parameters")
    return bundle.to(device).eval().requires_grad_(False), ck["source"]
