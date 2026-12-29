"""Time-shared x0 correction inside one frozen U-Net's full differentiable DDIM trajectory."""
from __future__ import annotations

import torch
from torch import nn

from ...semantic_reverse.paired_path import Schedule
from . import evidence as ev

METHODS = ("paired", "local", "direction", "joint")
LEVEL = 20
BUDGET = 8/255
DIRECTION_WEIGHT = 2.
EDGE_WEIGHT = .5
NOISE_WEIGHT = .25


def local_enabled(method):
    if method not in METHODS:
        raise ValueError("Unknown ablation")
    return method in ("local", "joint")


def directional(method):
    if method not in METHODS:
        raise ValueError("Unknown ablation")
    return method in ("direction", "joint")


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Sequential(nn.SiLU(), nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
                                  nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x):
        return x+.5*self.conv(x)


class Update(nn.Module):
    """The same number of channels and trainable weights in all four ablations."""
    def __init__(self, width=32):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(4+ev.CHANNELS, width, 3, padding=1),
                                    *(Block(width, d) for d in (1, 2, 4, 1)),
                                    nn.SiLU(), nn.Conv2d(width, 1, 3, padding=1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, observed, noisy, prior, relative_time, maps):
        code = torch.cat(((observed-.14)/.12, (noisy-observed)/BUDGET,
                          (prior-observed)/BUDGET, torch.full_like(prior, relative_time), maps), 1)
        return prior+BUDGET*self.layers(code)


def predict(update, board, k, observed, state, eps, context):
    """Add a correction before the x0 clip, and reconstruct epsilon for the DDIM transition."""
    index = board.grid[k]
    a, b = board.ab[index]
    inv, ratio = board.inv[index]
    prior = .5*(inv*state-ratio*eps+1)
    noisy = .5*(state/a+1)
    raw = update(observed, noisy, prior, (b/a)/board.sigma, context)
    return raw, prior


def advance(board, k, state, raw):
    prediction = raw.clamp(0, 1)
    clean = 2*prediction-1
    a, b = board.ab[board.grid[k]]
    ap, bp = board.ab[board.grid[k+1]] if k+1 < len(board.grid) else (1., 0.)
    return ap*clean+bp*((state-a*clean)/b), prediction


def noise(pur, state, index):
    t = torch.full((len(state),), index, dtype=torch.long, device=state.device)
    return pur.noise_model(state, t)[:, :1]


def trajectory(pur, update, board, observed, field, maps, *, record=None, stop=None, active=None):
    """Prefixes are used only for training. With stop=None all 20 updates remain differentiable."""
    state = board.start(observed, field)
    if stop is not None and not 0 <= stop < len(board.grid):
        raise ValueError("Invalid trajectory prefix")
    for k, index in enumerate(board.grid):
        if stop == k:
            return state
        eps = noise(pur, state, index)
        if update is None or (active is not None and k not in active):
            state, base = board.advance(state, eps, k)
            view = (base+1)*.5
        else:
            raw, _ = predict(update, board, k, observed, state, eps, maps)
            state, view = advance(board, k, state, raw)
        if record is not None:
            record(k, view)
    return view


def projection(change, delta):
    if delta.ndim != 4 or delta.shape != change.shape:
        raise ValueError("Expected paired image changes")
    return (change*delta).flatten(1).sum(1)/delta.square().flatten(1).sum(1).clamp_min(1.e-10)


def loss(raw, clean, observed, state, board, k, method):
    """Equal clean/PGD slots with common noise and the corresponding on-path noise target."""
    if not clean.shape == observed.shape or raw.shape != state.shape or len(raw) != 2*len(clean):
        raise ValueError("Unpaired loss slots")
    target = torch.cat((clean, clean))
    a, b = board.ab[board.grid[k]]
    # Scale epsilon MSE by sigma_t^2 / (sigma_t^2 + budget^2) to avoid an exploding late loss.
    true_noise = (state-a*(2*target-1))/b
    estimated_noise = (state-a*(2*raw-1))/b
    sigma = .5*b/a
    eps_loss = (estimated_noise-true_noise).square().mean()*(sigma**2/(sigma**2+BUDGET**2))
    normalized = (raw-target)/BUDGET
    pixels = normalized.square().mean()
    edges = .5*sum(ev.gradient(normalized, dim).square().mean() for dim in (-1, -2))
    clean_view, adv_view = raw.clamp(0, 1).chunk(2)
    gain = projection(adv_view-clean_view, observed-clean)
    direction = gain.square().mean()
    value = pixels+EDGE_WEIGHT*edges+NOISE_WEIGHT*eps_loss
    if directional(method):
        value = value+DIRECTION_WEIGHT*direction
    return value, torch.stack((pixels, edges, eps_loss, direction, gain.mean())).detach()


def context(pur, x, fields, gain, calibration, *, donor=None, shuffle=False):
    """Real inference uses the current chip at every stage. Swaps are offline diagnostics."""
    if len(fields) != 2:
        raise ValueError("Two independent reference fields are required")
    source = x if donor is None else donor
    views = [ev.observe(pur, source, z, gain) for z in fields]
    if shuffle:
        views = [ev.shuffle(v) for v in views]
    maps, _, _ = ev.predict(x, views, calibration)
    scale = calibration["variance"].to(x).sqrt().view(1, -1, 1, 1)
    return maps/scale


def empty_context(x):
    return x.new_zeros((len(x), ev.CHANNELS, *x.shape[-2:]))


class Purifier(nn.Module):
    """A single shared U-Net plus a time-shared output correction, with no classifier input."""
    def __init__(self, pur, update, method, gain, calibration):
        super().__init__()
        self.pur = pur
        self.update = update
        self.board = Schedule(pur.process, LEVEL)
        self.method, self.gain = method, gain
        self.register_buffer("coef", calibration["map"][0])
        self.register_buffer("intercept", calibration["map"][1])
        self.register_buffer("variance", calibration["variance"])

    def forward(self, x, *, field=None, references=None, record=None):
        if field is None:
            field = torch.randn_like(x)
        if local_enabled(self.method):
            if references is None:
                references = (torch.randn_like(x), torch.randn_like(x))
            calibration = dict(map=(self.coef, self.intercept), variance=self.variance)
            maps = context(self.pur, x, references, self.gain, calibration)
        else:
            maps = empty_context(x)
        return trajectory(self.pur, self.update, self.board, x, field, maps, record=record)
