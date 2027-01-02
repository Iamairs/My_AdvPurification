"""Clean validation only: separate Adam step size from additive noise in five-step ScoreOpt-O."""
from __future__ import annotations

import hashlib
import random

import torch

from ...common.artifacts import atomic_json
from ...common.data import make_dataset, dataset_fingerprint
from ...common.models.classifier import load_classifier
from ...common.evaluation.arithmetic import evaluation_arithmetic
from ..aaopt_puriflow import optimization, protocol as p, report, structure
from ..diffpure.reference_mechanism.image_measures import measures
from .sampler import ScoreOptO


def subset():
    ds = make_dataset(p.r.configuration("mstar"), "val", full=True)
    if len(ds) != 413 or ds.manifest_sha256 != p.r.sar.MANIFEST:
        raise ValueError("MSTAR validation split changed")
    by_class = [[] for _ in range(10)]
    for i, row in enumerate(ds.records):
        key = hashlib.sha256(("puriflow/validation/v1/"+row["output"]).encode()).hexdigest()
        by_class[ds.class_to_idx[row["class"]]].append((key, i))
    indices = [sorted(group)[j][1] for j in range(10) for group in by_class]
    images, labels, ids = zip(*(ds[i] for i in indices))
    if list(labels) != list(range(10))*10 or any(not item.startswith("val/") for item in ids):
        raise ValueError("Expected balanced validation IDs only")
    return torch.stack(images), torch.tensor(labels), list(ids)


@torch.no_grad()
def path(prior, init, seed, recipe):
    """Observe all steps without influencing the score loss. Assert parity with the real sampler."""
    original = ScoreOptO(prior, recipe)(init, seed=seed)
    t = random.Random(seed)
    generator = torch.Generator(device=init.device).manual_seed(seed)
    state, moments = 2*init-1, (0., 0., 0)
    steps = []
    for _ in range(recipe["steps"]):
        sigma = torch.tensor(t.uniform(recipe["t_min"], recipe["t_max"]), device=state.device, dtype=torch.float64)
        noise = torch.randn(state.shape, generator=generator, device=state.device)
        with torch.enable_grad():
            x = state.detach().requires_grad_()
            clean = prior(x+sigma*noise, sigma)
            grad, = torch.autograd.grad((x-clean).square().mean(), x)
        state, moments = optimization.adam(state, grad, moments, recipe["lr"])
        steps.append(((state+1)/2).clamp(0, 1))
    torch.testing.assert_close(original, steps[-1], rtol=0, atol=1e-6)
    return torch.stack(steps, 1)


@torch.no_grad()
def diagnose(device):
    x, y, ids = subset()
    pipe = p.Pipeline("mstar", device)
    prior = pipe.additive()
    cfg = p.r.sar.configuration()
    fp = dataset_fingerprint(make_dataset(cfg, "val", full=True))
    reader = cfg["classifier"]
    net, info = load_classifier(reader["checkpoint"], device, fp["classes"], expected_data=fp, settings=reader)
    if info["sha256"] != p.r.sar.READER:
        raise ValueError("Wrong validation classifier")
    spec = p.sr.settings()
    mdsr = p.sr.load_mdsr(device)
    clean = x[:, 0].numpy()
    rows, seed = [], p.settings()["seed"]
    for use_sr in [False, True]:
        init = torch.cat([p.sr.resize(batch.to(device), mdsr).cpu() for batch in x.split(8)]) if use_sr else x
        for lr in (.1, .01):
            for lo, hi in ((.4, .6), (.15, .35)):
                cfg = dict(spec["iosd"], lr=lr, t_min=lo, t_max=hi)
                parts = [path(prior, init[i:i+8].to(device), seed+i, cfg).cpu() for i in range(0, len(x), 8)]
                states = torch.cat((init[:, None], torch.cat(parts)), dim=1)
                for j, state in enumerate(states.unbind(1)):
                    result = structure.characterize(clean, state[:, 0].numpy())
                    q = measures(state.to(device), x.to(device))
                    pred = torch.cat([net(batch.to(device)).argmax(1).cpu() for batch in state.split(16)])
                    shift = 0. if j == 0 else float((state-states[:, j-1]).abs().mean()*255)
                    rows.append(dict(sr=int(use_sr), lr=lr, sigma_low=lo, sigma_high=hi, step=j, n=len(x),
                                     correct=int((pred==y).sum()), mean_abs_step=shift,
                                     rmse=float(q["rmse"].mean()), bright_iou=float(q["bright_iou"].mean()),
                                     **{k:float(v.mean()) for k, v in result.items()}))
                a = rows[-1]
                print("validation", use_sr, lr, lo, a["correct"], "SSIM %.4f far correlation %.4f" %
                      (a["ssim64"], a["far_corr"]), flush=True)
    out = p.DOC / "mstar"
    report.store(out / "validation_iosd.csv", rows)
    atomic_json(out / "validation_iosd.json",
                dict(ids=ids, labels=y.tolist(), classifier=info["sha256"],
                     prior=pipe.hashes["prior"], sr=spec["mdsr"], seed=seed, batch=8, split="val"))


if __name__ == "__main__":
    with evaluation_arithmetic("strict_fp32"):
        diagnose(p.r.rgb.only_device())
