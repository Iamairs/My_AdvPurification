"""Portable inference without training pairs, cached test inputs, or clean labels."""

import json

import torch
from torch import nn

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, build_diffusion

from .gates import TextureGate
from .policies import AdaptivePurifier


class TextureEvidence(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        logit = self.net(x)[0]
        return {"fixed": torch.ones_like(logit), "texture": logit.sigmoid()}, None


def load_bundle(
    path, *, device="cpu", layout="attention", floor=1, fixed=False, bf16=False
):
    """Load a texture-controlled policy from the extracted bundle directory."""
    path = resolve_path(path)
    cfg = json.loads((path / "policy.json").read_text(encoding="utf8"))
    if cfg["format"] != "advpur_regional_texture_v1" or cfg["gate"] != "texture":
        raise ValueError("Unknown policy")
    if layout not in ("attention", "uniform", "shift", "center", "structure"):
        raise ValueError("This inference bundle excludes the exploratory local model")
    for name in ("classifier.pt", "ema.pt", "texture.pt"):
        if file_hash(path / name) != cfg["files"][name]:
            raise ValueError(f"Different model file {name}")
    model_config = cfg["diffusion"]
    unet, process = build_diffusion(model_config, device)
    unet.load_state_dict(
        torch.load(path / "ema.pt", weights_only=True, map_location="cpu")
    )
    if torch.device(device).type == "cuda":
        unet.to(memory_format=torch.channels_last)
    prior = DiffusionPurifier(
        unet,
        process,
        model_config,
        {
            "noise_steps": cfg["grid"][0],
            "sampling_steps": len(cfg["grid"]) - 1,
            "sampler": "ddim",
            "ddim_eta": cfg["eta"],
            "gradient_checkpointing": True,
            "resize_to_model": False,
        },
    )
    classifier, info = load_classifier(
        path / "classifier.pt", device, expected_classes=cfg["classes"]
    )
    if info["sha256"] != cfg["classifier"]:
        raise ValueError("Different classifier")
    texture = TextureGate()
    texture.load_state_dict(
        torch.load(path / "texture.pt", weights_only=True, map_location="cpu")
    )
    texture.to(device=device, memory_format=torch.channels_last)
    return (
        AdaptivePurifier(
            prior,
            classifier,
            TextureEvidence(texture),
            cfg["grid"],
            cfg["eta"],
            cfg["high"],
            "fixed" if fixed else "texture",
            layout,
            floor=floor,
            bf16=bf16,
        )
        .eval()
        .requires_grad_(False)
    )
