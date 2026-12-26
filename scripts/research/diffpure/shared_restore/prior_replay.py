"""Accelerate frozen benchmark inputs. Each graph must reproduce the standard eager path exactly."""
from contextlib import contextmanager
from types import SimpleNamespace
import torch

import study as s
import replay
import graph_step
from advpur.research.diffpure.shared_restore import cues


class Prior:
    """One graph covers multiple timesteps via the time tensor. It never includes DDIM."""
    def __init__(self, shared, device):
        self.shared = shared
        self.pur = shared.purifier
        self.process = self.pur.process
        if (self.process.rescale_timesteps or list(self.process.timestep_map) != list(range(1000)) or
                self.process.model_mean_type.name != "EPSILON"):
            raise ValueError("This optimization needs the registered 1000-step epsilon process")
        self.coef = tuple(torch.as_tensor(getattr(self.process, name), dtype=torch.float32, device=device)
                          for name in ("sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod",
                                       "sqrt_recip_alphas_cumprod", "sqrt_recipm1_alphas_cumprod"))
        holder = SimpleNamespace(backbone=self.pur.model)
        self.runner = replay.ExactReplay(self.forward, s.BS, lambda: graph_step.cached_embedding(holder, device))
        self.verified = set()

    def forward(self, image, noise, t):
        a, b, c, d = (values[t, None, None, None] for values in self.coef)
        state = a*(2*image-1)+b*noise
        out = self.pur.noise_model(state, t)[:, :1]
        z = (c*state-d*out).clamp(-1, 1)
        return dict(estimate=((z+1)*.5).clamp(0, 1))

    def low(self, x, level):
        t = torch.full((len(x),), level-1, device=x.device, dtype=torch.long)
        z = self.runner(x, torch.zeros_like(x), t)["estimate"]
        if (level, len(x)) not in self.verified:
            torch.testing.assert_close(z, cues.neutral(self.shared, x, level), rtol=0, atol=0)
            self.verified.add((level, len(x)))
        return z


@contextmanager
def cached_masks(device):
    """Keep constant channel selectors alive across graph replays."""
    original = cues.masked
    selectors = {m: torch.tensor([i in use for i in range(len(cues.FIELDS))], device=device,
                                  dtype=torch.float32)[None, :, None, None] for m, use in cues.MODES.items()}

    def apply(fields, mode):
        if fields.dtype != torch.float32:
            raise ValueError("Unexpected readout dtype")
        if len(cues.MODES[mode]) == len(cues.FIELDS):
            return fields
        return fields*selectors[mode]

    try:
        cues.masked = apply
        yield selectors
    finally:
        cues.masked = original


class Generation:
    def __init__(self, paths, control, device):
        self.paths, self.control = paths, control
        self.prior = Prior(paths.model, device)
        self.generate = replay.ExactReplay(self.run, s.BS, lambda: cached_masks(device))
        self.verified = set()

    def run(self, x, low, a, b, plus, minus, vplus, vminus, first, second, other):
        row = dict(plus=plus, minus=minus, vplus=vplus, vminus=vminus, ddim=first, pair2=second)
        levels = (low, a, b)
        if self.control:
            return self.paths.controls(x, row, other, estimates=levels)
        return self.paths.primary(x, row, estimates=levels)

    def __call__(self, x, saved, other=None):
        low = [self.prior.low(x, k) for k in (8, 16, 48)]
        keys = ("plus", "minus", "vplus", "vminus", "ddim", "pair2")
        tensors = [saved[k].to(x.device) for k in keys]
        alt = other if self.control else tensors[2]
        images = self.generate(x, *low, *tensors, alt)
        if len(x) not in self.verified:
            direct = self.paths.controls(x, saved, other) if self.control else self.paths.primary(x, saved)
            torch.testing.assert_close(images, direct, atol=0, rtol=0)
            self.verified.add(len(x))
        return images
