"""Independent SGID implementation for conditional MSTAR restoration."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from ...common.models.conditional_unet import ConditionalUNet
from ...common.models.haar import haar_merge, haar_split


def _blur(image, kernel):
    pad = kernel.shape[-1] // 2
    image = F.conv2d(F.pad(image, (pad, pad, 0, 0), mode="replicate"), kernel)
    return F.conv2d(F.pad(image, (0, 0, pad, pad), mode="replicate"), kernel.transpose(-2, -1))


def _ssim_loss(output, target):
    def mean(x):
        return F.avg_pool2d(x, 7, stride=1, padding=3, count_include_pad=False)

    output, target = output.float(), target.float()
    mu_x, mu_y = mean(output), mean(target)
    vx = (mean(output.square()) - mu_x.square()).clamp_min(0)
    vy = (mean(target.square()) - mu_y.square()).clamp_min(0)
    covariance = mean(output * target) - mu_x * mu_y
    return 1 - (((2 * mu_x * mu_y + .01 ** 2) * (2 * covariance + .03 ** 2)) /
                ((mu_x.square() + mu_y.square() + .01 ** 2) * (vx + vy + .03 ** 2))).mean()


class AdaptiveStructure(nn.Module):
    """Soft Harris–Laplace selection keeps the threshold head differentiable."""
    scales = (.8, 1.4, 2.)

    def __init__(self, width, temperature):
        super().__init__()
        self.temperature = temperature
        for index, sigma in enumerate(self.scales):
            radius = math.ceil(sigma * 2)
            offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
            weights = torch.exp(-.5 * (offsets / sigma).square())
            self.register_buffer(f"kernel_{index}", (weights / weights.sum()).reshape(1, 1, 1, -1))
        self.register_buffer("dx", torch.tensor([-.5, 0., .5]).reshape(1, 1, 1, 3))
        self.register_buffer("laplacian", torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).reshape(1, 1, 3, 3))
        self.threshold = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, 1))
        self.reconstruct = nn.Sequential(nn.Conv2d(2, width, 3, padding=1), nn.SiLU(),
                                         nn.Conv2d(width, 1, 3, padding=1), nn.Sigmoid())

    def forward(self, observed):
        # Derivative calculations stay in float32 so weak SAR responses survive AMP.
        with torch.autocast(device_type=observed.device.type, enabled=False):
            observed = observed.float()
            threshold = self.threshold(torch.stack(
                (observed.mean((1, 2, 3)), observed.std((1, 2, 3), unbiased=False)), dim=1))
            threshold = .05 + .6 * threshold.sigmoid()[..., None, None]
            harris, laplace = [], []
            for index, sigma in enumerate(self.scales):
                kernel = getattr(self, f"kernel_{index}")
                smooth = _blur(observed, kernel)
                dx = F.conv2d(F.pad(smooth, (1, 1, 0, 0), mode="replicate"), self.dx) * sigma
                dy = F.conv2d(F.pad(smooth, (0, 0, 1, 1), mode="replicate"), self.dx.transpose(-2, -1)) * sigma
                xx, yy, xy = (_blur(values, kernel) for values in (dx.square(), dy.square(), dx * dy))
                harris.append((xx * yy - xy.square() - .04 * (xx + yy).square()).relu())
                laplace.append(F.conv2d(F.pad(smooth, (1, 1, 1, 1), mode="replicate"),
                                        self.laplacian).abs() * sigma ** 2)
            laplace = torch.cat(laplace, dim=1)
            weights = (laplace / laplace.amax(dim=1, keepdim=True).clamp_min(1e-6) / self.temperature).softmax(dim=1)
            response = (torch.cat(harris, dim=1) * weights).sum(dim=1, keepdim=True)
            response = response / response.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            local_max = F.max_pool2d(response, 3, stride=1, padding=1)
            selection = ((response - threshold) / self.temperature).sigmoid()
            selection = selection * ((response - local_max) / self.temperature).sigmoid()
        return self.reconstruct(torch.cat((observed * selection, selection), dim=1))


class DirectionalDetails(nn.Module):
    """At each location, fuse three wavelet directions using structure cross-attention."""
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.query = nn.Conv2d(3, 3 * width, 3, padding=1, groups=3)
        self.key = nn.Conv2d(3, 3 * width, 3, padding=1, groups=3)
        self.value = nn.Conv2d(3, 3 * width, 3, padding=1, groups=3)
        self.update = nn.Sequential(nn.Conv2d(6 * width, 3 * width, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(3 * width, 3, 3, padding=1))

    def forward(self, observed, guidance):
        n, _, h, w = observed.shape
        query = self.query(observed).reshape(n, 3, self.width, h, w)
        key = self.key(guidance).reshape_as(query)
        value = self.value(observed).reshape_as(query)
        scores = torch.einsum("nidhw,njdhw->nijhw", query, key) / math.sqrt(self.width)
        fused = torch.einsum("nijhw,njdhw->nidhw", scores.softmax(dim=2), value)
        return observed + self.update(torch.cat((query.flatten(1, 2), fused.flatten(1, 2)), dim=1))


class SGID(nn.Module):
    def __init__(self, settings, sampling):
        super().__init__()
        width = int(settings["width"])
        self.variant = settings["variant"]
        self.nfe = int(sampling["sampling_steps"])
        self.beta_min = float(settings["beta_min"])
        self.beta_max = float(settings["beta_max"])
        self.min_time = float(settings["min_time"])
        self.structure_weight = float(settings["structure_weight"])
        self.detail_weight = float(settings["detail_weight"])
        temperature = float(settings["keypoint_temperature"])
        if self.variant not in {"low_frequency", "high_frequency", "full"} or sampling["sampler"] != "vpsde":
            raise ValueError("Invalid SGID variant or sampler")
        if width < 4 or width % 4 or self.nfe < 2 or not 0 < self.beta_min <= self.beta_max:
            raise ValueError("Invalid SGID width or noise schedule")
        if not 0 < self.min_time < 1 or temperature <= 0 or min(self.structure_weight, self.detail_weight) < 0:
            raise ValueError("Invalid SGID endpoint, threshold temperature or loss weight")
        self.structure = AdaptiveStructure(width, temperature) if self.variant == "full" else None
        self.details = DirectionalDetails(width) if self.variant != "low_frequency" else None
        self.network = ConditionalUNet(width, 5, checkpointing=sampling["gradient_checkpointing"])

    def _coefficients(self, time):
        log_alpha = -self.beta_min * time - .5 * (self.beta_max - self.beta_min) * time.square()
        return (.5 * log_alpha).exp(), (-torch.expm1(log_alpha)).sqrt()

    @staticmethod
    def _bands(x):
        return [subband * .5 for subband in haar_split(2 * x - 1)]

    def _condition(self, observed):
        low, *details = self._bands(observed)
        details = torch.cat(details, dim=1)
        guide_low = torch.zeros_like(low)
        guide_high = torch.zeros_like(details)
        structure = None
        if self.structure is not None:
            structure = self.structure(observed)
            guide_low, *high = self._bands(structure)
            guide_high = torch.cat(high, dim=1)
        if self.details is not None:
            details = self.details(details, guide_high)
        return torch.cat((low, details, guide_low), dim=1), details, structure

    def training_loss(self, clean, observed, *, auxiliary):
        condition, details, structure = self._condition(observed)
        low, *clean_details = self._bands(clean)
        time = torch.rand(len(clean), device=clean.device) * (1 - self.min_time) + self.min_time
        alpha, sigma = self._coefficients(time[:, None, None, None])
        noise = torch.randn_like(low)
        predicted, _ = self.network(alpha * low + sigma * noise, time, condition)
        diffusion_loss = F.mse_loss(predicted, noise)
        total, terms = diffusion_loss, {"diffusion_loss": diffusion_loss}
        if self.details is not None:
            detail_loss = F.l1_loss(details, torch.cat(clean_details, dim=1))
            total = total + self.detail_weight * detail_loss
            terms["detail_loss"] = detail_loss
        if structure is not None and auxiliary:
            structure_loss = F.l1_loss(structure, clean) + _ssim_loss(structure, clean)
            total = total + self.structure_weight * structure_loss
            terms["structure_loss"] = structure_loss
        return total, terms

    def forward(self, observed):
        condition, details, _ = self._condition(observed)
        state = torch.randn_like(condition[:, :1])
        times = torch.linspace(1., self.min_time, self.nfe, device=observed.device)
        for time, following in zip(times[:-1], times[1:]):
            _, sigma = self._coefficients(time)
            beta = self.beta_min + (self.beta_max - self.beta_min) * time
            step = time - following
            noise, _ = self.network(state, time.expand(len(observed)), condition)
            # Reverse-time Euler–Maruyama, with s(x,t) = -epsilon(x,t) / sigma(t).
            state = state + step * beta * (.5 * state - noise / sigma)
            state = state + (step * beta).sqrt() * torch.randn_like(state)
        time = times[-1]
        alpha, sigma = self._coefficients(time)
        noise, _ = self.network(state, time.expand(len(observed)), condition)
        low = ((state - sigma * noise) / alpha).clamp(-1, 1)
        return (haar_merge(low, *details.split(1, dim=1)) + .5).clamp(0, 1)
