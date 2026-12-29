"""A time-independent convolutional Gaussian denoiser for matched-input ablations."""
import torch
from torch import nn
from torch.nn import functional as F


def pair(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.SiLU())


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = pair(1, 24)
        self.mid = pair(24, 48)
        self.low = pair(48, 96)
        self.up = pair(96+48, 48)
        self.top = pair(48+24, 24)
        self.out = nn.Conv2d(24, 1, 1)

    def forward(self, noisy):
        high = self.stem(noisy)
        mid = self.mid(F.avg_pool2d(high, 2))
        low = self.low(F.avg_pool2d(mid, 2))
        u = self.up(torch.cat((F.interpolate(low, scale_factor=2), mid), 1))
        v = self.top(torch.cat((F.interpolate(u, scale_factor=2), high), 1))
        return self.out(v).sigmoid()
