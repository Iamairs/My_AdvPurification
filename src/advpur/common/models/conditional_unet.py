"""Time-conditioned backbone for the independently implemented SAR restorers."""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class TimeResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_width):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(4, in_channels), nn.SiLU(),
                                   nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.time = nn.Linear(time_width, out_channels)
        self.second = nn.Sequential(nn.GroupNorm(4, out_channels), nn.SiLU(),
                                    nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.skip = (nn.Identity() if in_channels == out_channels
                     else nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x, time):
        return self.skip(x) + self.second(self.first(x) + self.time(time)[..., None, None])


class ConditionalUNet(nn.Module):
    def __init__(self, width, condition_channels, enhancement=nn.Identity, checkpointing=False):
        super().__init__()
        self.checkpointing = checkpointing
        time_width = width * 4
        self.register_buffer("frequencies", torch.exp(
            -math.log(10000.) * torch.arange(width // 2) / (width // 2)), persistent=False)
        self.time_mlp = nn.Sequential(nn.Linear(width, time_width), nn.SiLU(),
                                      nn.Linear(time_width, time_width))
        self.stem = nn.Conv2d(1 + condition_channels, width, 3, padding=1)
        levels = (width, 2 * width, 3 * width)
        self.encoder = nn.ModuleList(TimeResidualBlock(c, c, time_width) for c in levels)
        self.encoder_enhancement = nn.ModuleList(enhancement(c) for c in levels)
        self.down = nn.ModuleList(nn.Conv2d(a, b, 4, stride=2, padding=1)
                                  for a, b in zip(levels, levels[1:]))
        self.middle = TimeResidualBlock(levels[-1], levels[-1], time_width)
        self.decoder = nn.ModuleList(TimeResidualBlock(a + b, b, time_width)
                                     for a, b in zip(reversed(levels[1:]), reversed(levels[:-1])))
        self.decoder_enhancement = nn.ModuleList(enhancement(c) for c in reversed(levels[:-1]))
        self.out = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(),
                                 nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, state, time, condition):
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(self._predict, state, time, condition, use_reentrant=False)
        return self._predict(state, time, condition)

    def _predict(self, state, time, condition):
        theta = time.float()[:, None] * self.frequencies[None] * 1000.
        encoded_time = self.time_mlp(torch.cat((theta.cos(), theta.sin()), dim=1))
        features = self.stem(torch.cat((state, condition), dim=1))
        skips = []
        for block, enhancement, down in zip(self.encoder, self.encoder_enhancement, self.down):
            features = enhancement(block(features, encoded_time))
            skips.append(features)
            features = down(features)
        features = self.encoder_enhancement[-1](self.encoder[-1](features, encoded_time))
        bottleneck = self.middle(features, encoded_time)
        features = bottleneck
        for block, enhancement, skip in zip(self.decoder, self.decoder_enhancement, reversed(skips)):
            features = F.interpolate(features, size=skip.shape[-2:], mode="nearest")
            features = enhancement(block(torch.cat((features, skip), dim=1), encoded_time))
        return self.out(features), bottleneck
