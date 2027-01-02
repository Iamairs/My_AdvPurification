"""Alternative Real-ESRGAN x2+ sensitivity control. Do not label it as ESRGAN."""
import torch
from torch import nn
from torch.nn import functional as F

from ...common.artifacts import file_hash
from ...common.config import resolve_path
from .super_resolution import settings


def conv(inputs, outputs):
    return nn.Conv2d(inputs, outputs, 3, padding=1)


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i+1}", conv(64+32*i, 32 if i < 4 else 64))

    def forward(self, x):
        taps = [x]
        for i in range(1, 5):
            layer = getattr(self, f"conv{i}")
            taps.append(F.leaky_relu(layer(torch.cat(taps, dim=1)), .2))
        return x + .2*self.conv5(torch.cat(taps, dim=1))


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

    def forward(self, x):
        return x + .2*self.rdb3(self.rdb2(self.rdb1(x)))


class RealX2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = conv(12, 64)
        self.body = nn.Sequential(*[RRDB() for _ in range(23)])
        self.conv_body, self.conv_hr = conv(64, 64), conv(64, 64)
        self.conv_up1, self.conv_up2 = conv(64, 64), conv(64, 64)
        self.conv_last = conv(64, 3)

    def forward(self, image):
        h = self.conv_first(F.pixel_unshuffle(image, 2))
        h = h + self.conv_body(self.body(h))
        for layer in (self.conv_up1, self.conv_up2):
            h = F.leaky_relu(layer(F.interpolate(h, scale_factor=2, mode="nearest")), .2)
        return self.conv_last(F.leaky_relu(self.conv_hr(h), .2))


def load_real(device):
    cfg = settings()["real_x2"]
    path = resolve_path(cfg["checkpoint"])
    if file_hash(path) != cfg["sha256"]:
        raise ValueError("Unexpected Real-ESRGAN EMA")
    net = RealX2()
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["params_ema"], strict=True)
    return net.requires_grad_(False).eval().to(device)
