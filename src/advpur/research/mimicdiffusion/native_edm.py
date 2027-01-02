"""Diagnostic reconstruction in additive-noise coordinates with the NVlabs Karras grid.

No MimicDiffusion EDM sampling code was published. These two interpretations of Eq. 14
are explicitly distinguished from the released VP code and the VP-coordinate study.
"""
from __future__ import annotations

import importlib.util

import torch
from torch import nn

from ...common.config import resolve_path
from . import edm, experiment as exp, resources as r, sampler, variants


def levels(device):
    hi, lo, rho = 80., .002, 7
    u = torch.arange(100, device=device, dtype=torch.float64) / 99
    return (hi**(1/rho) + u * (lo**(1/rho) - hi**(1/rho))) ** rho


def factor(sigma, interpretation):
    if interpretation == "signal":
        return (1 + sigma.square()).square()
    if interpretation == "noise":
        return 1 / sigma.square()
    raise ValueError("Unknown definition of sigma")


def extra(metadata, mode):
    return dict(network=metadata, sampler="Heun", intervals=100, evaluations=199, sigma_min=.002,
                sigma_max=80., grid_power=7, churn=0., interpretation=mode,
                code=r.rgb.code(__file__, edm.__file__))


def recipes(metadata):
    cfg = variants.variants("cifar10")["spatial"]
    return {"heun_" + mode: (cfg, metadata["sha256"], extra(metadata, mode)) for mode in ("noise", "signal")}


class NativeEDM(nn.Module):
    """100 intervals, single dual guidance update after each complete guided step."""
    def __init__(self, net, mode):
        super().__init__()
        self.net = net.eval().requires_grad_(False)
        self.spec = variants.variants("cifar10")["spatial"]
        if mode not in ("noise", "signal", "unconditional"):
            raise ValueError("Unexpected native EDM protocol")
        self.mode = mode

    def step(self, x, t, next_t, estimate):
        # Heun's method for the probability-flow ODE, with the terminal Euler step.
        d = (x - estimate.double()) / t
        dt = next_t - t if next_t is not None else -t
        endpoint = x + dt * d
        if next_t is None:
            return endpoint
        correction = self.net(endpoint, next_t, force_fp32=True)
        final_slope = (endpoint - correction.double()) / next_t
        return x + dt * (.5 * d + .5 * final_slope)

    def forward(self, image, *, seed=None, callback=None, raw=False):
        if (image.ndim != 4 or tuple(image.shape[1:]) != (3, 32, 32) or not len(image)
                or image.dtype != torch.float32 or not image.isfinite().all() or image.min() < 0 or image.max() > 1):
            raise ValueError("Native EDM requires [0,1] FP32 CIFAR-10 RGB tensors")
        grid = levels(image.device)
        state = sampler.initial(image, sampler.generator(image, seed)).double() * grid[0]
        ref = (image - .5) * 2
        op = sampler.cubic_operator(32, image.device)
        graph = torch.is_grad_enabled() and image.requires_grad
        for i, sigma in enumerate(grid):
            correction = None
            if self.mode != "unconditional" and self.spec.first <= i <= self.spec.last:
                with torch.enable_grad():
                    if not state.requires_grad:
                        state = state.detach().requires_grad_()
                    estimate = self.net(state, sigma, force_fp32=True)
                    # Unit root_a here. The coefficient is explicit in additive-noise coordinates.
                    derivative = sampler.paper_grad(state, estimate, ref, sigma.new_ones(()), self.spec, op, graph)
                    correction = factor(sigma, self.mode) * derivative
                if not graph:
                    estimate, state = estimate.detach(), state.detach()
            else:
                estimate = self.net(state, sigma, force_fp32=True)
            state = self.step(state, sigma, grid[i+1] if i < 99 else None, estimate)
            if correction is not None:
                state = state - correction
            if callback is not None:
                callback(i, estimate.detach(), state.detach(), None if correction is None else correction.detach())
        result = (state / 2 + .5).float()
        return result if raw else result.clamp(0, 1)


@torch.no_grad()
def compare(net, device):
    cfg = r.plan()["edm"]
    with edm.source(cfg):
        path = resolve_path(cfg["source"]) / "generate.py"
        spec = importlib.util.spec_from_file_location("nvlabs_generate", path)
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        dummy = torch.zeros((2,3,32,32), device=device)
        noise = sampler.initial(dummy, sampler.generator(dummy, 71))
        expected = upstream.edm_sampler(net, noise, num_steps=100, randn_like=torch.zeros_like)
    found = NativeEDM(net, "unconditional")(dummy, seed=71, raw=True)
    ref = (expected / 2 + .5).float()
    torch.testing.assert_close(found, ref, atol=1e-6, rtol=0)
    return dict(max_error=float((found-ref).abs().max()), reference=r.digest([ref]),
                actual=r.digest([found]), count=len(dummy), intervals=100, model_calls=199,
                source=cfg["commit"], seed=71, scale="unclipped FP32 display domain")


@torch.no_grad()
def run(device):
    dataset = "cifar10"
    study = r.load(dataset, device)
    net, metadata = edm.load(device)
    doc = r.DOC / dataset
    data = r.sar.read_json(doc / "cohort.json")
    if any(data[k] != v for k, v in study.audit.items()):
        raise ValueError("Unexpected fixed inputs")
    check = compare(net, device)
    print("NVlabs reference", check, flush=True)
    exp.bind(doc / "heun.json", check)
    for name, (settings, sha, detail) in recipes(metadata).items():
        model = NativeEDM(net, detail["interpretation"])
        for route in r.ROUTES:
            stamp = exp.identity(data, name, route, settings, sha, detail)
            path = exp.cache_path(dataset, name, route)
            if path.with_suffix(".json").exists():
                stats = exp.cache.cached(path, stamp)
            else:
                rows = []
                for start in range(0, len(study.ids), exp.BATCH):
                    sl = slice(start, start+exp.BATCH)
                    x, y = (study.images[key][sl].to(device) for key in ("clean", route))
                    trace = []
                    raw = model(y, seed=r.plan()["test"]["seed"]+start, raw=True,
                                callback=exp.observe(x, y, trace))
                    values = exp.score(study, raw, x, y)
                    values["trace"] = torch.stack(trace,1)
                    rows.append({k: v.cpu() for k,v in values.items()})
                stats = {k: torch.cat([v[k] for v in rows]) for k in rows[0]}
                if any(not v.isfinite().all() or v.size(0) != 200 for v in stats.values()):
                    raise ValueError("Invalid data")
                exp.cache.stamped_save(path, stats, stamp)
            print(name, route, int((stats["pred"] == study.labels).sum()), "RMSE",
                  float(stats["rmse"].mean()), "clip", float(stats["clipped"].mean()), flush=True)
