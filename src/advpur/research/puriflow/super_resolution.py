"""Frozen 2x MDSR and scale-matched interpolation controls."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
import yaml

from ...common.artifacts import file_hash
from ...common.config import ROOT, resolve_path

CONFIG = ROOT / "configs/research/puriflow/study.yaml"
MDSR = "4a78bedfdb8fb1ad81b4bce9e13a907c0355a2ab52adafe2da868f9bb9096311"


def settings():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


class Block(nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(64, 64, kernel, padding=kernel//2),
                                  nn.ReLU(), nn.Conv2d(64, 64, kernel, padding=kernel//2))

    def forward(self, image):
        return image + self.body(image)


class MDSR2(nn.Module):
    """Only the ×2 branch is executed. Load all ×2/3/4 parameters strictly."""
    def __init__(self):
        super().__init__()
        self.sub_mean = nn.Conv2d(3, 3, 1)
        self.head = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1))
        self.pre_process = nn.ModuleList(nn.Sequential(Block(5), Block(5)) for _ in range(3))
        self.body = nn.Sequential(*[Block(3) for _ in range(80)], nn.Conv2d(64, 64, 3, padding=1))
        up = []
        for factors in [(2,), (3,), (2, 2)]:
            layers = []
            for f in factors:
                layers.extend([nn.Conv2d(64, 64*f*f, 3, padding=1), nn.PixelShuffle(f)])
            up.append(nn.Sequential(*layers))
        self.upsample = nn.ModuleList(up)
        self.tail = nn.Sequential(nn.Conv2d(64, 3, 3, padding=1))
        self.add_mean = nn.Conv2d(3, 3, 1)

    def forward(self, image):
        h = self.pre_process[0](self.head(self.sub_mean(image*255)))
        residual = self.body(h)
        return self.add_mean(self.tail(self.upsample[0](h+residual))) / 255


def load_mdsr(device):
    spec = settings()["mdsr"]
    path = resolve_path(spec["checkpoint"])
    if (spec["sha256"] != MDSR or file_hash(path) != MDSR or spec["scale"] != 2
            or spec["down"] != "area" or spec["gray"] != "rgb_mean"):
        raise ValueError("Check MDSR model and data domain")
    net = MDSR2()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return net.requires_grad_(False).eval().to(device)


def resize(image, model, down="area"):
    """SR → linear decimation → clip. None means a bicubic ×2 control with identical decimation."""
    if image.ndim != 4 or image.shape[1] not in (1, 3):
        raise ValueError("Expected BCHW, one SAR channel or three RGB channels")
    rgb = image.expand(-1, 3, -1, -1) if image.size(1) == 1 else image
    if model is not None:
        high = model(rgb)
    else:
        high = F.interpolate(rgb, scale_factor=2, mode="bicubic", align_corners=False)
    if high.shape != (*rgb.shape[:2], 2*rgb.shape[2], 2*rgb.shape[3]):
        raise ValueError("Expected twofold SR")
    if down == "area":
        result = F.avg_pool2d(high, 2)
    elif down == "bicubic_aa":
        result = F.interpolate(high, size=rgb.shape[-2:], mode="bicubic", align_corners=False, antialias=True)
    else:
        raise ValueError(down)
    if image.size(1) == 1:
        result = result.mean(dim=1, keepdim=True)
    return result.clamp(0, 1)
