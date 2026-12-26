"""Deterministic single-pass deployment of the periodic low-time model. No location input."""
import torch
from torch import nn

from ....common.artifacts import file_hash
from ....common.config import resolve_path
from ....common.models.diffusion import build_diffusion
from .joint import JointDenoiser
from .single import SingleRestore
from .translation import boundary


FORMAT = "mstar_single_periodic_v1"


class PeriodicRestore(SingleRestore):
    """The training condition is the low-time vector from the current input itself."""

    def __init__(self, denoiser, linear, classes):
        super().__init__(denoiser, linear, classes, source="self")
        # Conv2d.padding_mode is NOT a state_dict entry. Reapply it before every load.
        self.periodic_layers = tuple(boundary(denoiser, True))

    def _outputs(self, x, noise, source):
        if source not in (None, "self"):
            raise ValueError("Periodic low-time training does not support high-time observations")
        return super()._outputs(x, noise, "self")


def restore_periodic(path, *, sha256=None, device="cpu"):
    """Read the deployment bundle without instantiating any image classifier or prior weights."""
    path = resolve_path(path)
    if sha256 is not None and file_hash(path) != sha256:
        raise ValueError("Different exported weights")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck.get("format") != FORMAT or ck.get("domain") != "mstar_soc_sqrt_v3"
            or ck.get("range") != [0, 1] or ck.get("source") != "self" or ck.get("low") != 16
            or ck.get("padding") != "circular" or ck.get("radius") != 8/255):
        raise ValueError("Expected the periodic low-time export")
    cfg = ck["model"]
    if (cfg["image_size"] != 128 or cfg["in_channels"] != 1 or not cfg["learn_sigma"]
            or cfg["diffusion_steps"] != 1000 or len(ck["classes"]) != 10):
        raise ValueError("Different SAR configuration")
    with torch.random.fork_rng(devices=[]):
        backbone, process = build_diffusion(cfg)
        net = JointDenoiser(backbone, process, torch.zeros(512), torch.ones(()))
        bundle = PeriodicRestore(net, nn.Linear(512, 10), ck["classes"])
    if (len(bundle.periodic_layers) != 66 or list(bundle.periodic_layers) != ck["layers"]
            or not torch.equal(net.alpha, ck["state"]["denoiser.alpha"])
            or not (ck["state"]["denoiser.scale"] > 0).item()):
        raise ValueError("Different periodic layers, time schedule or descriptor normalization")
    bundle.load_state_dict(ck["state"], strict=True)
    if not all(torch.isfinite(t).all() for t in bundle.state_dict().values()):
        raise ValueError("Nonfinite parameters")
    return bundle.to(device).eval().requires_grad_(False), bundle.source
