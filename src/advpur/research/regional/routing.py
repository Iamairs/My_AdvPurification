"""Continuous, per-image spatial allocation. No true labels or paired inputs."""

import itertools

import torch
import torch.nn.functional as F


def resize(x, size):
    return F.interpolate(x, size, mode="bilinear", align_corners=False)


def relative(field):
    centered = field - field.mean((-2, -1), keepdim=True)
    scale = (centered.square().mean((-2, -1), keepdim=True) + 1e-6).sqrt()
    return (centered / scale).sigmoid()


def structure(x):
    """Class-independent importance proxy for cropped single-channel SAR chips."""
    mean = F.avg_pool2d(x, 8)
    context = F.avg_pool2d(mean, 5, 1, 2, count_include_pad=False)
    texture = (F.avg_pool2d(x.square(), 8) - mean.square()).clamp_min(1e-8).sqrt()
    peak = F.max_pool2d(x, 8) - mean
    return relative(texture + 0.5 * peak + (mean - context).abs())


def attention(classifier, x):
    """ResNet stage L2 maps in the spirit of Divide and Conquer, with soft fusion."""
    backbone = classifier.backbone
    z = backbone.maxpool(
        backbone.relu(backbone.bn1(backbone.conv1(classifier.normalize(x))))
    )
    maps = []
    for stage in (backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4):
        z = stage(z)
        maps.append(relative(resize(z.norm(dim=1, keepdim=True), (16, 16))))
    return torch.stack(maps).mean(0)


def allocate(priority, size):
    # Piecewise differentiable, exact per-chip mean zero and range within [-1, 1].
    field = resize(priority, size)
    field = field - field.mean((-2, -1), keepdim=True)
    return field / field.abs().amax((-2, -1), keepdim=True).clamp_min(1e-5)


def joint_priority(s, a):
    return a - 0.6 * s + 0.3 * a * s


def routes(s, a, att, size):
    a = relative(a)
    # More correction for suspicious areas. Preserve structure especially when
    # suspicion is low. At high suspicion important sites still get recovery.
    joint = joint_priority(s, a)
    weights = {
        k: allocate(v, size)
        for k, v in {
            "attention": att,
            "protect": -s,
            "emphasize": s,
            "A": a,
            "joint": joint,
            "additive": a - 0.6 * s,
        }.items()
    }
    weights["uniform"] = torch.zeros_like(weights["joint"])
    weights["shift"] = weights["joint"].roll((size[0] // 2, size[1] // 2), (-2, -1))
    return weights


def restore(x, delta, allocation):
    return (x - (0.7 + 0.3 * allocation) * delta).clamp(0, 1)


def regional_ddim(purifier, x, noise, allocation):
    """Project unreleased sites onto their known forward path, then denoise jointly.

    T is a count (120..240). Every site follows the same noise realization.
    One fractional transition handles times between consecutive grid points.
    """
    if purifier.sampler != "ddim" or purifier.sampling.get("ddim_eta", 0) != 0:
        raise ValueError("Expected deterministic reverse DDIM")
    process = purifier.process
    clean_domain = x * 2 - 1
    strength = 180 + 60 * allocation
    grid = (240, 210, 180, 150, 120, 90, 60, 30, 1, 0)
    state = None
    for current, previous in itertools.pairwise(grid):
        tick = torch.full((len(x),), current - 1, dtype=torch.long, device=x.device)
        if state is None:
            state = process.q_sample(clean_domain, tick, noise=noise)
        pred = process.p_mean_variance(
            purifier.noise_model, state, tick, clip_denoised=True
        )["pred_xstart"]
        if previous == 0:
            return ((1 + pred) / 2).clamp(0, 1)
        alpha = float(process.alphas_cumprod[current - 1])
        prev_alpha = float(process.alphas_cumprod[previous - 1])
        eps = (state - alpha**0.5 * pred) / (1 - alpha) ** 0.5
        state = prev_alpha**0.5 * pred + (1 - prev_alpha) ** 0.5 * eps
        if previous >= 120:
            known = process.q_sample(
                clean_domain, tick - (current - previous), noise=noise
            )
            gate = ((strength - previous) / (current - previous)).clamp(0, 1)
            state = torch.lerp(known, state, gate)


class RegionalPurifier(torch.nn.Module):
    """Single-view joint inference with a trained Restorer and optional DDIM prior.

    Passing a frozen ResNet selects classifier importance instead of SAR salience.
    Specify a fresh random field per draw for reproducible stochastic evaluation.
    """

    def __init__(self, restorer, prior=None, classifier=None):
        super().__init__()
        self.restorer = restorer
        self.prior = prior
        self.classifier = classifier

    def forward(self, x, noise=None, return_maps=False):
        if x.ndim != 4 or x.shape[1:] != (1, 128, 128):
            raise ValueError("Expected MSTAR [B,1,128,128]")
        d, a = self.restorer(x)
        s = structure(x) if self.classifier is None else attention(self.classifier, x)
        w = allocate(joint_priority(s, relative(a)), x.shape[-2:])
        if self.prior is None:
            if noise is not None:
                raise ValueError("Noise is only used with DDIM")
            z = restore(x, d, w)
            t = 0.7 + 0.3 * w
        else:
            if noise is None:
                noise = torch.randn_like(x)
            if noise.shape != x.shape:
                raise ValueError("Noise and image shapes differ")
            z = regional_ddim(self.prior, x, noise, w)
            t = 180 + 60 * w
        if return_maps:
            return z, {"S": s, "A": a, "T": t}
        return z
