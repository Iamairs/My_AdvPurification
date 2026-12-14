"""Independent DiLCA implementation for conditional MSTAR restoration."""
import torch
import torch.nn.functional as F
from torch import nn

from ...common.models.conditional_unet import ConditionalUNet
from ...common.models.haar import haar_merge, haar_split


def _refinement(channels):
    return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1),
                         nn.LeakyReLU(.1), nn.Conv2d(channels, channels, 3, padding=1))


class DualDomainBlock(nn.Module):
    """SMM dilated spatial branches, WFEM subband refinement and CFM gates."""
    def __init__(self, channels):
        super().__init__()
        group = channels // 4
        self.spatial = nn.ModuleList(nn.Conv2d(group, group, 3, padding=d, dilation=d)
                                     for d in (1, 3, 5))
        self.refine = _refinement(channels)
        self.spatial_out = nn.Conv2d(channels, channels, 3, padding=1)
        self.low = _refinement(channels)
        self.high = _refinement(channels * 3)
        middle = max(4, group)
        self.channel_gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, middle, 1),
                                          nn.LeakyReLU(.1), nn.Conv2d(middle, channels, 1), nn.Sigmoid())
        self.spatial_gate = nn.Sequential(nn.Conv2d(channels, middle, 1), nn.LeakyReLU(.1),
                                          nn.Conv2d(middle, 1, 1), nn.Sigmoid())

    def forward(self, features):
        groups = features.chunk(4, dim=1)
        branches = [conv(group) for conv, group in zip(self.spatial, groups)]
        spatial = self.spatial_out(features + self.refine(torch.cat([*branches, groups[-1]], dim=1)))
        low, *details = haar_split(features)
        high = torch.cat(details, dim=1)
        wavelet = haar_merge(low + self.low(low), *(high + self.high(high)).chunk(3, dim=1))
        fused = spatial + wavelet
        channel_weighted = fused * self.channel_gate(fused)
        return channel_weighted * self.spatial_gate(channel_weighted)


class DiLCA(nn.Module):
    def __init__(self, settings, sampling):
        super().__init__()
        width = int(settings["width"])
        self.contrast_weight = float(settings["contrast_weight"])
        self.temperature = float(settings["temperature"])
        self.num_steps = int(settings["diffusion_steps"])
        self.nfe = int(sampling["sampling_steps"])
        self.sampler = sampling["sampler"]
        if width < 4 or width % 4 or self.contrast_weight < 0 or self.temperature <= 0:
            raise ValueError("Invalid DiLCA width, contrast weight or temperature")
        if not 2 <= self.num_steps or not 1 <= self.nfe <= self.num_steps:
            raise ValueError("Invalid DiLCA diffusion or sampling steps")
        if self.sampler not in {"ddim", "ddpm"} or (self.sampler == "ddpm" and self.nfe != self.num_steps):
            raise ValueError("DiLCA DDPM requires all diffusion steps; DDIM supports respacing")
        beta_start, beta_end = float(settings["beta_start"]), float(settings["beta_end"])
        if not 0 < beta_start <= beta_end < 1:
            raise ValueError("Invalid DiLCA beta schedule")
        self.network = ConditionalUNet(width, 1, DualDomainBlock, sampling["gradient_checkpointing"])
        self.projection = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
                                        nn.Linear(width * 12, width * 2), nn.SiLU(),
                                        nn.Linear(width * 2, width))
        betas = torch.linspace(beta_start, beta_end, self.num_steps, dtype=torch.float64)
        self.register_buffer("alphas", (1 - betas).cumprod(dim=0).float())

    def _noise_prediction(self, state, steps, observed):
        return self.network(state, (steps + 1) / self.num_steps, observed)

    def _draw(self, clean, observed):
        steps = torch.randint(self.num_steps, (len(clean),), device=clean.device)
        alpha = self.alphas[steps, None, None, None]
        noise = torch.randn_like(clean)
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
        predicted, features = self._noise_prediction(noisy, steps, observed)
        return F.mse_loss(predicted, noise), features

    def training_loss(self, clean, observed, *, auxiliary):
        first, features_first = self._draw(clean, observed)
        if not auxiliary:
            return first, {"diffusion_loss": first}
        # Both ablation arms use the same two diffusion views.
        second, features_second = self._draw(clean, observed)
        denoising = (first + second) * .5
        contrast = denoising.new_zeros(())
        if self.contrast_weight and len(clean) > 1:
            anchors = F.normalize(self.projection(features_first).float(), dim=1)
            positives = F.normalize(self.projection(features_second).float(), dim=1)
            logits = anchors @ positives.T / self.temperature
            target = torch.arange(len(clean), device=clean.device)
            contrast = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) * .5
        return denoising + self.contrast_weight * contrast, {
            "diffusion_loss": denoising, "contrast_loss": contrast,
        }

    def forward(self, observed):
        state = torch.randn_like(observed)
        times = ([self.num_steps - 1] if self.nfe == 1
                 else torch.linspace(self.num_steps - 1, 0, self.nfe, dtype=torch.float64).round().long().tolist())
        for index, step in enumerate(times):
            steps = torch.full((len(observed),), step, device=observed.device, dtype=torch.long)
            alpha = self.alphas[step]
            predicted, _ = self._noise_prediction(state, steps, observed)
            clean = ((state - (1 - alpha).sqrt() * predicted) / alpha.sqrt()).clamp(0, 1)
            if index == len(times) - 1:
                return clean
            previous = self.alphas[times[index + 1]]
            if self.sampler == "ddim":
                noise = (state - alpha.sqrt() * clean) / (1 - alpha).sqrt()
                state = previous.sqrt() * clean + (1 - previous).sqrt() * noise
            else:
                beta = 1 - alpha / previous
                mean = previous.sqrt() * beta * clean + (alpha / previous).sqrt() * (1 - previous) * state
                variance = beta * (1 - previous) / (1 - alpha)
                state = mean / (1 - alpha) + variance.sqrt() * torch.randn_like(state)
        raise RuntimeError("Empty DiLCA sampling schedule")
