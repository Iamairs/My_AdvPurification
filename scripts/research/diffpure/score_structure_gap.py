"""Single-view separation, with targets and clean references used only by the scorer."""

import argparse
import json

import torch
from torch import nn
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from fit_structure_gap import Head, load, masked, normalize, METHODS, project
from probe_trajectory_information import SEEDS, rms
from summarize_trajectory_information import write


def infer(net, cols, x, q, stat, goal, dev):
    obs = normalize(torch.cat([x, q], dim=2), stat)
    h = torch.cat(
        [
            net(masked(batch.to(dev), cols)).cpu()
            for batch in obs.flatten(0, 1).split(64)
        ]
    ).view_as(q)
    return q - h if goal == "normal" else h


def take(t, idx):
    return t.flatten(1).gather(1, idx)


def metrics(pred, ref, q, raw, peak, threshold):
    delta = q - q[:1]
    diff = pred - ref
    cosine = lambda a, b: F.cosine_similarity(a.flatten(1), b.flatten(1))
    ix = delta.abs().flatten(1).topk(102, 1).indices
    signed = take(pred, ix) * take(delta, ix).sign()
    rawix = raw.abs().flatten(1).topk(102, 1).indices
    rawsigned = take(pred, rawix) * take(raw, rawix).sign()
    paired = ref.abs().flatten(1).kthvalue(973, 1).values[:, None]
    return dict(
        error=rms(pred - delta),
        mag=rms(pred),
        peak=rms(take(pred, peak)),
        direction=cosine(pred, delta),
        raw_cos=cosine(pred, raw),
        hit=(signed > paired).float().mean(1),
        raw_hit=(rawsigned > paired).float().mean(1),
        val_hit=(signed > threshold).float().mean(1),
        val_rate=(pred.abs() > threshold).flatten(1).float().mean(1),
        sign=(signed > 0).float().mean(1),
        target=rms(delta),
        ref_rms=rms(q[:1]).expand(len(q)),
        remaining=(diff * delta).flatten(1).sum(1)
        / delta.flatten(1).square().sum(1).clamp_min(1e-8),
        normal_cos=cosine(q - pred, q[:1].expand_as(q)),
        paired_rank=(take(pred.abs() - ref.abs(), ix) > 0).float().mean(1),
    )


def score(data, est, split, method, seed, path, threshold, rows):
    q = data["q"][:, :, path : path + 1]
    ix = project(data["x"][0, :, :1]).abs().flatten(1).topk(102, 1).indices
    for lo in range(0, len(data["ids"]), 20):
        # In each block, dimension 0 enumerates sources for one original chip.
        for j in range(lo, min(lo + 20, len(data["ids"]))):
            values = metrics(
                est[:, j],
                est[:1, j],
                q[:, j],
                data["raw"][:, j],
                ix[j : j + 1].expand(len(est), -1),
                threshold,
            )
            for i, source in enumerate(data["names"]):
                rows.append(
                    dict(
                        split=split,
                        sample=data["ids"][j],
                        label=int(data["labels"][j]),
                        source=source,
                        method=method,
                        seed=seed,
                        path=path,
                        threshold=float(threshold),
                        **{k: v[i].item() for k, v in values.items()},
                    )
                )


@torch.no_grad()
def main(out):
    dev = torch.device("cuda")
    rows = []
    saved = {}
    info = dict(weights={}, settings=file_hash(out / "settings.json"))
    val, test = load(out, "val"), load(out, "test")
    for seed in SEEDS:
        archive = out / f"models_{seed}.pt"
        info["weights"][seed] = file_hash(archive)
        ck = torch.load(archive, weights_only=True)
        assert ck["methods"] == METHODS and ck["settings"] == info["settings"]
        nets = nn.ModuleDict({k: Head() for k in METHODS}).to(dev).eval()
        nets.load_state_dict(ck["weights"])
        for key in ("unchanged", *METHODS):
            for path in range(2):
                estimates = []
                for data in (val, test):
                    q = data["q"][:, :, path : path + 1]
                    if key == "unchanged":
                        est = q
                    else:
                        cols, goal, view = METHODS[key]
                        est = infer(
                            nets[key], cols, data["x"], q, ck["stats"][view], goal, dev
                        )
                    assert est.isfinite().all()
                    estimates.append(est)
                if path == 0:
                    limit = torch.quantile(estimates[0][0].abs(), 0.95)
                    # Match the amount of residual clean activity using validation only.
                    gain = rms(estimates[0][0]).mean() / rms(val["q"][0, :, :1]).mean()
                for split, data, est in zip(("val", "test"), (val, test), estimates):
                    score(data, est, split, key, seed, path, limit, rows)
                    if path == 0 and split == "test" and seed == 61:
                        saved[key] = est[:, :10].clone()
                    if key != "unchanged":
                        score(
                            data,
                            data["q"][:, :, path : path + 1] * gain,
                            split,
                            "shrink_" + key,
                            seed,
                            path,
                            gain * torch.quantile(val["q"][0, :, :1].abs(), 0.95),
                            rows,
                        )
        print(seed, len(rows), flush=True)
    torch.save(saved, out / "examples.pt")
    write(out / "scores.csv", rows)
    (out / "evaluation.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    args = parser.parse_args()
    torch.set_num_threads(3)
    main(ROOT / args.trace / "spatial/structure_gap")
