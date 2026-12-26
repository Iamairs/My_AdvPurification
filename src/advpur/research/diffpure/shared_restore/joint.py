"""An integrated denoiser: one encoder, one decoder, a pooled semantic output and bounded image output.

The original 42026 training optimizes epsilon only. The otherwise unused second
output channel is trained as an image residual here. It must not be interpreted
as a learned noise variance. There is no classifier in the forward pass.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ....common.models.upstream import guided_package


class SemanticHead(nn.Module):
    """Learn a globally pooled regression on the bottleneck, without position labels."""

    def __init__(self, channels, target_dim):
        super().__init__()
        self.stem = nn.Sequential(nn.GroupNorm(16, channels), nn.SiLU(),
                                  nn.Conv2d(channels, 128, 3, padding=1), nn.GroupNorm(16, 128),
                                  nn.SiLU(), nn.Conv2d(128, 128, 3, padding=1), nn.SiLU())
        self.linear = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 384), nn.SiLU(), nn.Linear(384, target_dim))

    def forward(self, h):
        z = self.stem(h).float().flatten(2)
        mean = z.mean(2)
        std = ((z-mean[:, :, None]).square().mean(2)+1e-6).sqrt()
        return self.linear(torch.cat([mean, std], dim=1)).float()


class JointDenoiser(nn.Module):
    """All image and descriptor paths share exactly one unconditional guided-diffusion U-Net."""

    def __init__(self, backbone, process, center, scale, *, feedback=True, low=16, actual=100, high=180):
        super().__init__()
        if backbone.out_channels != 2 or backbone.in_channels != 1 or backbone.num_classes is not None:
            raise ValueError("This readout needs the unconditional two-output grayscale prior")
        if (center.ndim != 1 or scale.numel() != 1 or scale.item() <= 0
                or not 1 <= low <= high <= len(process.alphas_cumprod) or not 0 <= actual <= high):
            raise ValueError("Invalid feature scaling or noise levels")
        self.backbone = backbone
        self.register_buffer("center", center.detach().clone())
        self.register_buffer("scale", scale.detach().clone())
        self.register_buffer("alpha", torch.as_tensor(process.alphas_cumprod, dtype=torch.float32).clone())
        self.low, self.actual, self.high = low, actual, high
        self.feedback = feedback
        self.radius = 8/255
        width = backbone.model_channels
        self.semantic = SemanticHead(int(width*backbone.channel_mult[-1]), center.numel())
        self.condition = nn.Sequential(nn.LayerNorm(center.numel()), nn.Linear(center.numel(), 4*width), nn.Tanh())
        self.sigma = math.sqrt(1/float(process.alphas_cumprod[low-1])-1)*.5

    def state(self, image, level, noise=None, actual=None):
        """Continuous observations. The network time and injected noise can differ."""
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("One grayscale plane required")
        t = torch.full((len(image),), level-1, device=image.device, dtype=torch.long)
        signal = image*2-1
        a = self.alpha[level-1]
        if noise is not None:
            if noise.shape != image.shape:
                raise ValueError("Unmatched field")
            q = level if actual is None else actual
            aq = self.alpha[q-1] if q else a.new_tensor(1.)
            signal = signal+((1-aq)/aq).sqrt()*noise
        return signal*a.sqrt(), t

    def encode(self, state, time, *, keep=True):
        """Use the pinned network's modules directly, exposing its middle features."""
        m = self.backbone
        embedding = guided_package()[0].timestep_embedding(time, m.model_channels)
        e = m.time_embed(embedding)
        h = state.to(m.dtype)
        skips = []
        for block in m.input_blocks:
            h = block(h, e)
            if keep:
                skips.append(h)
        return m.middle_block(h, e), e, skips

    def decode(self, h, embedding, skips, hint=None):
        if len(skips) != len(self.backbone.output_blocks):
            raise ValueError("Mismatched skip tensors")
        if hint is not None:
            # Add the semantic prediction only after the clean-feature prediction.
            # The network's ordinary random-time epsilon forward remains unchanged.
            embedding = embedding+self.condition((hint-self.center)/self.scale).to(embedding.dtype)
        for block, skip in zip(self.backbone.output_blocks, reversed(skips)):
            h = block(torch.cat([h, skip], dim=1), embedding)
        return self.backbone.out(h.float()).float()

    def vector(self, h):
        return self.center+self.scale*self.semantic(h)

    def observe(self, x, noise):
        state, time = self.state(x, self.high, noise, self.actual)
        h, _, _ = self.encode(state, time, keep=False)
        return self.vector(h)

    def estimate(self, x, plus=None, *, source="early"):
        state, time = self.state(x, self.low)
        h, embedding, skips = self.encode(state, time)
        v = self.vector(h)
        if source not in ("early", "self", "none"):
            raise ValueError("Invalid source of the low-time condition")
        if self.feedback and source == "early" and (plus is None or plus.shape != v.shape):
            raise ValueError("One early descriptor per query required")
        hint = None if not self.feedback or source == "none" else (v if source == "self" else plus)
        out = self.decode(h, embedding, skips, hint)
        # Reuse the mean implied by epsilon and correct it with the other channel.
        shift = self.radius*torch.tanh(out[:, 1:]-self.sigma/self.radius*out[:, :1])
        return (x+shift).clamp(0, 1), v

    def forward(self, x, noise=None, *, paired=True, source="early"):
        hint = None
        if self.feedback and source == "early":
            noise = torch.randn_like(x) if noise is None else noise
            hint = self.observe(x, noise)
            if paired:
                hint = (hint+self.observe(x, -noise))*.5
        return self.estimate(x, hint, source=source)[0]


def angular_error(prediction, target):
    return (F.normalize(prediction, dim=1)-F.normalize(target, dim=1)).square().sum(1).mean()
