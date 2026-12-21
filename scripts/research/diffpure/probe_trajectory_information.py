"""Matched single-view probes. No clean references or labels in the forward path."""

import argparse
import csv
import json
import time
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.models.classifier import load_classifier
from advpur.research.diffpure.bias import Bias
from advpur.research.diffpure.bias_bands import radial_dct

# Columns: input, terminal-minus-input, known noise, 5 estimates-minus-terminal.
MASKS = {
    "A": [1, 0, 0] + [0] * 5,
    "B": [1, 1, 0] + [0] * 5,
    "C": [1, 1, 0] + [1] * 5,
    "D": [1, 1, 1] + [0] * 5,
    "E": [1] * 8,
}
SEEDS = (61, 62, 63)
STEPS = 500


def long(x):
    return radial_dct(x, high=1 / 32)


def features(view, noise):
    x, z = (F.avg_pool2d(view[k], 4) for k in ("x", "z"))
    return torch.cat((x, z - x, noise, view["frames"] - z), dim=1)


def load_data(out, proto, split):
    names = ["clean", "pgd10"] if split != "test" else ["clean", "pgd", "autoattack"]
    samples = proto[split]["ids"]
    result = {k: [] for k in ("features", "target", "raw", "z", "labels")}
    for start in range(0, len(samples), 10):
        data = torch.load(out / f"{split}_{start:03d}.pt", weights_only=True)
        assert (
            list(data["ids"]) == samples[start : start + 10]
            and data["ticks"] == proto["ticks"]
        )
        for k, v in data["config"].items():
            assert proto[k] == json.loads(json.dumps(v))
        views = [data["views"][key] for key in names]
        result["features"].append(
            torch.stack([features(v, data["noise"]) for v in views])
        )
        for key, field in (("target", "z"), ("raw", "x")):
            stack = torch.stack([v[field] for v in views])
            if field == "z":
                result["z"].append(stack)
            result[key].append(
                255 * long((stack - stack[:1]).flatten(0, 1)).view_as(stack)
            )
        result["labels"].append(data["labels"][None])
    return {k: torch.cat(v, dim=1) for k, v in result.items()}


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Bias(False).net
        self.net[0] = nn.Conv2d(8, 24, 3, padding=1)

    def forward(self, features):
        field = self.net(features).tanh() * 8
        return long(
            F.interpolate(field, scale_factor=4, mode="bilinear", align_corners=False)
        )


def fit(train, seed, device, out):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    values = train["features"].to(device)
    mean = values.mean((0, 1, 3, 4), keepdim=True)
    std = values.std((0, 1, 3, 4), keepdim=True).clamp_min(1e-6)
    values = (values - mean) / std
    target = train["target"].to(device)
    init = Probe()
    models = nn.ModuleDict({k: deepcopy(init) for k in MASKS}).to(device)
    masks = {
        k: torch.tensor(m, device=device).view(1, -1, 1, 1) for k, m in MASKS.items()
    }
    opt = torch.optim.AdamW(models.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0002)
    history = []
    start = time.monotonic()
    for step in range(1, STEPS + 1):
        idx = torch.randint(values.shape[1], (12,), generator=rng)
        x = values[:, idx].flatten(0, 1)
        y = target[:, idx].flatten(0, 1)
        losses = torch.stack(
            [(model(x * masks[k]) - y).square().mean() for k, model in models.items()]
        )
        opt.zero_grad(set_to_none=True)
        losses.sum().backward()
        opt.step()
        sched.step()
        history.append(losses.detach())
        if step % 100 == 0:
            print(
                seed,
                step,
                torch.stack(history[-100:]).mean(0).tolist(),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    assert torch.stack(history).isfinite().all()
    payload = dict(
        mean=mean.cpu(),
        std=std.cpu(),
        weights=models.cpu().state_dict(),
        loss=torch.stack(history).cpu(),
        seed=seed,
        steps=STEPS,
        masks=MASKS,
        protocol=file_hash(out / "protocol.json"),
    )
    torch.save(payload, out / f"probe_{seed}.tmp")
    (out / f"probe_{seed}.tmp").replace(out / f"probe_{seed}.pt")


def rms(x):
    return x.square().flatten(1).mean(1).sqrt()


@torch.no_grad()
def evaluate(test, out, seed, classifier, ids, device, split):
    payload = torch.load(out / f"probe_{seed}.pt", weights_only=True)
    assert payload["protocol"] == file_hash(out / "protocol.json")
    assert payload["steps"] == STEPS and payload["masks"] == MASKS
    models = nn.ModuleDict({k: Probe() for k in MASKS})
    models.load_state_dict(payload["weights"])
    models.to(device).eval()
    values = ((test["features"] - payload["mean"]) / payload["std"]).flatten(0, 1)
    labels = test["labels"][0]
    clean_long = long(
        F.interpolate(
            test["features"][0, :, :1],
            scale_factor=4,
            mode="bilinear",
            align_corners=False,
        )
    )
    high = clean_long.abs().flatten(1).topk(1638, 1).indices
    rows = []
    for key in ["none", *MASKS]:
        if key == "none":
            pred = torch.zeros_like(test["target"])
        else:
            mask = torch.tensor(MASKS[key], device=device).view(1, -1, 1, 1)
            pred = torch.cat(
                [
                    models[key](batch.to(device) * mask).cpu()
                    for batch in values.split(32)
                ]
            ).view_as(test["target"])
        assert pred.isfinite().all()
        # At each image's matched clean false-alarm rate, for evaluation only.
        threshold = pred[0].abs().flatten(1).kthvalue(15565, 1).values[:, None]
        sources = (
            ("clean", "pgd", "autoattack") if split == "test" else ("clean", "pgd10")
        )
        for i, source in enumerate(sources):
            estimate = pred[i]
            target = test["target"][i]
            corrected = (test["z"][i] - estimate / 255).clamp(0, 1)
            categories = torch.cat(
                [
                    classifier(batch.to(device)).argmax(1).cpu()
                    for batch in corrected.split(32)
                ]
            )
            peak = target.abs().flatten(1).topk(1638, 1).indices
            signed = (
                estimate.flatten(1).gather(1, peak)
                * target.flatten(1).gather(1, peak).sign()
            )
            stats = dict(
                error=rms(estimate - target),
                raw_error=rms(estimate - test["raw"][i]),
                magnitude=rms(estimate),
                target_rms=rms(target),
                cleaned_error=rms(255 * long(corrected - test["z"][0])),
                cosine=F.cosine_similarity(estimate.flatten(1), target.flatten(1)),
                same_sign=(signed > 0).float().mean(1),
                hit=(signed > threshold).float().mean(1),
                strong_clean_edit=rms(estimate.flatten(1).gather(1, high)),
                correct=(categories == labels).long(),
                pred=categories,
            )
            for n, sid in enumerate(ids):
                rows.append(
                    dict(
                        split=split,
                        seed=seed,
                        sample=sid,
                        source=source,
                        probe=key,
                        label=labels[n].item(),
                        **{k: v[n].item() for k, v in stats.items()},
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace
    out = root / "spatial/trajectory_information"
    proto = json.loads((out / "protocol.json").read_text(encoding="utf8"))
    assert set(proto["test"]["ids"]).isdisjoint(proto["train"]["ids"])
    torch.set_num_threads(3)
    device = torch.device("cuda")
    if not args.score_only:
        train = load_data(out, proto, "train")
        for seed in SEEDS:
            fit(train, seed, device, out)
    cfg = json.loads((root / "metadata.json").read_text(encoding="utf8"))["config"]
    classifier, ci = load_classifier(cfg["paths"]["base_classifier"], device)
    assert ci["sha256"] == proto["classifier"]
    rows = []
    for split in ("val", "test"):
        if split in proto:
            test = load_data(out, proto, split)
            for seed in SEEDS:
                rows.extend(
                    evaluate(
                        test, out, seed, classifier, proto[split]["ids"], device, split
                    )
                )
    with (out / "scores.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
