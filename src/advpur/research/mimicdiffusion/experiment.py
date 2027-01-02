"""Fixed-input comparisons. No attacks, model fitting or parameter selection in the test loop."""
from __future__ import annotations

import time
from dataclasses import asdict

import torch

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import resolve_path
from ..diffpure.cifar10_readout.measure import rgb_metrics
from ..diffpure.mstar_linear.cross_attack import protocol as cache
from ..diffpure.reference_mechanism.image_measures import measures
from . import resources as r, sampler

BATCH = 16
MONITOR = (0, 20, 21, 30, 40, 49, 50, 55, 60, 65, 70, 75, 80, 81, 85, 89, 90, 95, 99)
TRACE_KEYS = ("estimate_rmse", "within_budget", "sign_difference", "all_far", "step_rms", "state_rms")


def public_methods(dataset):
    cfg = r.plan()["official"]
    base = dict(rho=cfg["strength"], reference_batch=cfg["reference_batch"])
    methods = {"public": sampler.Guidance(**base), "diffpure": None}
    if dataset == "mstar":
        methods["scaled"] = sampler.Guidance(**dict(base, rho=cfg["strength"] * 16))
    return methods


def bind(path, data):
    if not path.exists():
        atomic_json(path, data)
    elif r.sar.read_json(path) != data:
        raise ValueError(f"Changed protocol at {path}")


def register(study, sha):
    data = dict(study.audit, prior=sha, batch=BATCH, settings=r.plan()["test"],
                torch=str(torch.__version__), fixed_inputs=True, arithmetic="strict_fp32",
                config=file_hash(r.CONFIG))
    bind(r.DOC / study.dataset / "cohort.json", data)
    return data


def identity(data, name, route, spec, sha, extra=None):
    return dict(data=json_hash(data), name=name, route=route, prior=sha,
                spec=None if spec is None else asdict(spec), extra=extra,
                sources=r.rgb.code(r.__file__, sampler.__file__, __file__))


def cache_path(dataset, name, route):
    return resolve_path(r.plan()["output"]) / dataset / name / (route + ".pt")


def observe(clean, image, values):
    """Read-only diagnostics, called after the reverse state is produced. Never a sampling input."""
    x, y = (clean - .5) * 2, (image - .5) * 2

    @torch.no_grad()
    def record(i, estimate, state, shift):
        if i not in MONITOR:
            return
        err = estimate - x
        far = err.abs().flatten(1) > 16 / 255
        changed = (err.sign() != (estimate - y).sign()).flatten(1)
        # Allow one unit of float roundoff at the boundary when checking the sign implication.
        if ((err.abs().flatten(1) > 16 / 255 + 5e-6) & changed).any():
            raise ValueError("Sign changed outside the known L-infinity bound")
        mag = torch.zeros_like(state) if shift is None else shift
        values.append(torch.stack([
            ((estimate / 2 + .5).clamp(0, 1) - clean).square().flatten(1).mean(1).sqrt() * 255,
            (~far).float().mean(1), changed.float().mean(1), far.all(1).float(),
            mag.flatten(1).square().mean(1).sqrt(), state.flatten(1).square().mean(1).sqrt(),
        ], 1))
    return record


@torch.no_grad()
def score(study, values, clean, source):
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite image before output clamping")
    image = values.clamp(0, 1)
    logits = study.reader(image)
    if not logits.isfinite().all():
        raise ValueError("Nonfinite prediction")
    quality = (measures if study.dataset == "mstar" else rgb_metrics)(image, clean)
    quality.update(clipped=(image != values).float().flatten(1).mean(1),
                   moved=(image-source).square().flatten(1).mean(1).sqrt()*255)
    return dict(image=image, pred=logits.argmax(1), **quality)


@torch.no_grad()
def evaluate(study, native, net, method, spec, route, device, *, edm=False):
    scale = study.shape
    purify = (sampler.MimicDiffusion(net, scale[1], scale[0], spec, edm=edm)
              if spec is not None else None)
    samples = []
    seed = r.plan()["test"]["seed"]
    for offset in range(0, len(study.ids), BATCH):
        sl = slice(offset, offset+BATCH)
        x, y = (study.images[k][sl].to(device) for k in ("clean", route))
        stream = seed + offset
        trace = []
        if method == "diffpure":
            z = sampler.initial(y, sampler.generator(y, stream))
            out = native(y, noise=z, brownian_entropy=710000 + stream)
        elif method == "input":
            out = y
        else:
            out = purify(y, seed=stream, raw=True, callback=observe(x, y, trace))
        if method == "public" and route == "clean" and offset == 0:
            parity = r.sar.read_json(r.DOC / study.dataset / "parity.json")
            if parity["reference_sha256"] != r.digest([out]):
                raise ValueError("First batch diverged from upstream")
        batch = score(study, out, x, y)
        if trace:
            batch["trace"] = torch.stack(trace, 1)
        samples.append({k: v.cpu() for k, v in batch.items()})
    result = {k: torch.cat([v[k] for v in samples]) for k in samples[0]}
    if any(v.size(0) != len(study.ids) or not v.isfinite().all() for v in result.values()):
        raise ValueError("Partial or nonfinite result")
    if method == "input" and result["pred"].tolist() != study.audit["inputs"][route]["predictions"]:
        raise ValueError("Source replay changed")
    return result


def run(study, net, native, sha, methods, device, *, edm=False, extra=None, routes=r.ROUTES):
    data = register(study, sha) if not edm else r.sar.read_json(r.DOC / study.dataset / "cohort.json")
    if any(data[k] != v for k, v in study.audit.items()):
        raise ValueError("Wrong study cohort")
    for name, spec in methods.items():
        for route in routes:
            start = time.monotonic()
            path = cache_path(study.dataset, name, route)
            stamp = identity(data, name, route, spec, sha, extra)
            if path.with_suffix(".json").exists():
                batch = cache.cached(path, stamp)
            else:
                batch = evaluate(study, native, net, name, spec, route, device, edm=edm)
                cache.stamped_save(path, batch, stamp)
            hits = (batch["pred"] == study.labels).sum().item()
            print(study.dataset, name, route, hits, "/", len(study.ids),
                  "RMSE %.3f SSIM %.4f clip %.4f" % tuple(float(batch[k].double().mean())
                                                        for k in ("rmse", "ssim", "clipped")),
                  "%.2fs" % (time.monotonic()-start), flush=True)
