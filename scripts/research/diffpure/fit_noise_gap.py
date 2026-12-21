"""Matched probes: actual/shuffled noise, raw prediction gap, and noise subtraction."""

import argparse
from copy import deepcopy
import json
import time

import torch
from torch import nn
import torch.nn.functional as F

from advpur.common.config import ROOT
from advpur.common.artifacts import file_hash
from probe_trajectory_information import Probe, SEEDS, STEPS, load_data

# Same 8-channel architecture as the previous experiment. Channel 3 is the initial gap.
COLUMNS = {
    "noise_without_end": ("x", None, "noise"),
    "wrong_noise": ("x", "edit", "wrong"),
    "gap": ("x", None, None, "gap"),
    "prediction": ("x", None, None, "eps"),
    "end_gap": ("x", "edit", None, "gap"),
    "noise_gap": ("x", "edit", "noise", "gap"),
    "filtered_end": ("x", "filtered"),
    "filtered_gap": ("x", None, None, "filtered_gap"),
}


def protocol(out):
    parent = out.parent / "trajectory_information"
    replay = json.loads((out / "replay.json").read_text(encoding="utf8"))
    assert file_hash(parent / "protocol.json") == replay["parent"]
    return json.loads((parent / "protocol.json").read_text(encoding="utf8")), replay


def observations(out, split):
    proto, replay = protocol(out)
    parent = out.parent / "trajectory_information"
    data = load_data(parent, proto, split)
    names = ["clean", "pgd", "autoattack"] if split == "test" else ["clean", "pgd10"]
    gaps = []
    noise = []
    for i in range(0, len(proto[split]["ids"]), 10):
        path = out / f"{split}_{i:03d}.pt"
        saved = torch.load(path, weights_only=True)
        assert file_hash(parent / path.name) == saved["source"]
        assert list(saved["ids"]) == proto[split]["ids"][i : i + 10]
        gaps.append(torch.stack([saved["gap"][key] for key in names]))
        noise.append(saved["noise"])
    data["gap"] = torch.cat(gaps, 1)
    data["noise"] = torch.cat(noise)
    data["scale"] = replay["scale"]
    data["ids"] = proto[split]["ids"]
    data["names"] = names
    return data


def fit_clean_filter(noise, response):
    # Global shift-invariant linear regression, trained on clean routes only.
    design = F.unfold(noise, 7, padding=3).transpose(1, 2).reshape(-1, 49).double()
    target = response.flatten().double()
    coef = torch.linalg.solve(design.T @ design, design.T @ target)
    return coef.float().reshape(1, 1, 7, 7)


def channels(data, kernels=None):
    x, edit, n = data["features"][:, :, :3].split(1, dim=2)
    g = F.avg_pool2d(data["gap"].flatten(0, 1), 4).view_as(x)
    if kernels is None:
        kernels = {
            key: fit_clean_filter(n[0], r[0]) for key, r in (("end", edit), ("gap", g))
        }
    # Same derangement for both routes, performed within each split.
    wrong = n.roll(1, 1)
    features = dict(
        x=x,
        edit=edit,
        noise=n,
        wrong=wrong,
        gap=g,
        eps=g / data["scale"] + n,
        filtered=edit - F.conv2d(n[0], kernels["end"], padding=3)[None],
        filtered_gap=g - F.conv2d(n[0], kernels["gap"], padding=3)[None],
    )
    return features, kernels


def normalize(features, stats=None):
    if stats is None:
        stats = {k: (v.mean(), v.std().clamp_min(1e-6)) for k, v in features.items()}
    return {k: (v - stats[k][0]) / stats[k][1] for k, v in features.items()}, stats


def assemble(features, cols):
    zero = torch.zeros_like(features["x"])
    return torch.cat(
        [features[k] if k else zero for k in (*cols, *([None] * (8 - len(cols))))],
        dim=2,
    )


def train(out, train_data, device):
    values, kernels = channels(train_data)
    norm, stats = normalize(values)
    inputs = {k: assemble(norm, c).to(device) for k, c in COLUMNS.items()}
    target = train_data["target"].to(device)
    start = time.monotonic()
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        init = Probe()
        models = nn.ModuleDict({k: deepcopy(init) for k in COLUMNS}).to(device)
        opt = torch.optim.AdamW(models.parameters(), lr=0.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0002)
        history = []
        for step in range(1, STEPS + 1):
            idx = torch.randint(target.shape[1], (12,), generator=rng)
            y = target[:, idx].flatten(0, 1)
            losses = torch.stack(
                [
                    (model(inputs[k][:, idx].flatten(0, 1)) - y).square().mean()
                    for k, model in models.items()
                ]
            )
            opt.zero_grad(set_to_none=True)
            losses.sum().backward()
            opt.step()
            sched.step()
            history.append(losses.detach())
            if step % 250 == 0:
                print(
                    seed,
                    step,
                    torch.stack(history[-100:]).mean(0).tolist(),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        assert torch.stack(history).isfinite().all()
        torch.save(
            dict(
                weights=models.cpu().state_dict(),
                stats=stats,
                kernels=kernels,
                steps=STEPS,
                seed=seed,
                loss=torch.stack(history).cpu(),
                columns=COLUMNS,
                protocol=file_hash(out / "replay.json"),
            ),
            out / f"fit_{seed}.pt",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    out = ROOT / args.trace / "spatial/noise_gap"
    torch.set_num_threads(3)
    train(out, observations(out, "train"), torch.device("cuda"))
