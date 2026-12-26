"""Paired displacement paths on one diffusion U-Net. The evaluation path never sees the target."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import fidelity, local


LEVELS = (16, 12, 8, 4)
SEQUENCES = {1: (16,), 2: (16, 8), 4: LEVELS}
MODES = ("single", "bridge", "bridge_single", "rollout")
SOURCES = ("update", "fixed", "none")


def schedule(model):
    if model.low != LEVELS[0]:
        raise ValueError("This controlled path starts at 16")
    a = model.alpha.detach().cpu().double()
    sigmas = [math.sqrt(1/float(a[t-1])-1) for t in LEVELS]
    scales = [s/sigmas[0] for s in sigmas]
    if not all(0 < b < a <= 1 for a, b in zip(scales, scales[1:])):
        raise ValueError("Nonmonotone path")
    return dict(zip(LEVELS+(0,), scales+[0.]))


def increments(scales, steps):
    if steps not in SEQUENCES:
        raise ValueError("Use one, two or four evaluations")
    seq = SEQUENCES[steps]
    return tuple((t, scales[t]-scales[u]) for t, u in zip(seq, seq[1:]+(0,)))


def predict(model, x, t, *, single, source="update", reference=None):
    """Predict the full displacement. Per-image integer t is 1-based."""
    if source not in SOURCES or not model.feedback:
        raise ValueError("Expected a trained low-time model with conditioning")
    if t.shape != (len(x),) or t.dtype != torch.long or x.ndim != 4 or x.shape[1] != 1:
        raise ValueError("One discrete time per grayscale image")
    index = t-1
    state = model.alpha[index, None, None, None].sqrt()*(2*x-1)
    h, embedding, skips = model.encode(state, index)
    feature = model.vector(h)
    hint = None if source == "none" else feature
    if source == "fixed" and reference is not None:
        if reference.shape != feature.shape:
            raise ValueError("A separate reference is required for every image")
        hint = reference
    out = model.decode(h, embedding, skips, hint)
    eps = model.sigma/model.radius*out[:, :1]
    arg = -eps if single else out[:, 1:]-eps
    return model.radius*torch.tanh(arg), feature


class PairedPath(nn.Module):
    """Integrate corrections in the input domain with a shared total displacement budget."""

    def __init__(self, model, *, steps, single=False, source="update", constant_time=False):
        super().__init__()
        if source not in SOURCES or not model.feedback:
            raise ValueError("Expected a trained low-time model with conditioning")
        self.model, self.source, self.single = model, source, single
        self.sequence = tuple((model.low if constant_time else t, rate)
                              for t, rate in increments(schedule(model), steps))

    def states(self, x):
        """Return all states and descriptors without detaching the first reference."""
        records, z, first = [], x, None
        for t, rate in self.sequence:
            level = torch.full((len(x),), t, device=x.device, dtype=torch.long)
            v, feature = predict(self.model, z, level, single=self.single, source=self.source, reference=first)
            if first is None:
                first = feature
            z = (z+rate*v).clamp(0, 1)
            records.append((z, feature))
        return records

    def forward(self, x):
        return self.states(x)[-1][0]


def fit_points(model, mode, scales, x, clean, t):
    """Training endpoints and weights. Only the interpolation ablation uses the paired clean input."""
    if mode not in MODES:
        raise ValueError("Unknown trajectory")
    single = mode in ("single", "bridge_single")
    if mode in ("bridge", "bridge_single"):
        fraction = scales[t, None, None, None]
        state = (1-fraction)*clean+fraction*x
    else:
        state = x
        t = torch.full_like(t, 16)
    v, feature = predict(model, state, t, single=single)
    proposal = (x+v).clamp(0, 1)
    if mode != "rollout":
        return ((proposal, feature, 1.),)
    mid = (x+(1-scales[8])*v).clamp(0, 1)
    w, updated = predict(model, mid, torch.full_like(t, 8), single=False)
    final = (mid+scales[8]*w).clamp(0, 1)
    return ((proposal, feature, .25), (final, updated, .75))


def objective(model, readers, batch, config, amp):
    x, clean, target, _unused, t, eps, levels = batch
    n = len(x)
    obj = config["loss"]
    ref = dict(current=target[:, :512], other=target[:, 512:])
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        endpoints = fit_points(model, config["mode"], config["scales"], x, clean[:n], levels)
        alpha = model.alpha[t, None, None, None]
        state = alpha.sqrt()*(2*clean[n:]-1)+(1-alpha).sqrt()*eps
        score = model.backbone(state, t)[:, :1].float()
    epsilon = F.mse_loss(score, eps)
    pixel, region, response, vector = (x.new_zeros(()) for _ in range(4))
    for image, feature, weight in endpoints:
        pixel = pixel+weight*local.paired_error(image, clean[:n])
        region = region+weight*fidelity.region_loss(image, clean[:n])
        vector = vector+weight*(F.mse_loss(feature, ref["current"])/model.scale.square())
        full = fidelity.compare(readers, image, ref, angular=obj["angle"], distribution=obj["distribution"])
        partial = x+obj["fraction"]*(image-x)
        weak = fidelity.compare(readers, partial, ref, angular=0., distribution=obj["attenuated"])
        response = response+weight*(full+weak)
    loss = pixel+obj["region"]*region+obj["epsilon"]*epsilon+obj["vector"]*vector+response
    return loss, torch.stack([z.detach() for z in (loss, pixel, epsilon, vector, response, region)])
