"""Fit a clean-only normal-response predictor for the multi-scale probe."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def features(x: torch.Tensor) -> torch.Tensor:
    m = F.avg_pool2d(x, 4)
    sd = (F.avg_pool2d(x.square(), 4) - m.square()).clamp_min(1e-8).sqrt()
    coarse = F.avg_pool2d(m, 9, 1, 4, count_include_pad=False)
    local = F.avg_pool2d(m, 3, 1, 1, count_include_pad=False)
    gx = F.pad(x.diff(dim=-1).abs(), (0, 1, 0, 0), mode="replicate")
    gy = F.pad(x.diff(dim=-2).abs(), (0, 0, 0, 1), mode="replicate")
    return torch.cat((m, sd, m - local, m - coarse, F.avg_pool2d(gx, 4), F.avg_pool2d(gy, 4)), 1)


class CurveNet(nn.Module):
    def __init__(self, levels: int):
        super().__init__()
        blocks = [nn.Conv2d(6, 32, 3, padding=1), nn.SiLU()]
        for dilation in (1, 2, 4, 2, 1):
            blocks += [nn.Conv2d(32, 32, 3, padding=dilation, dilation=dilation), nn.SiLU()]
        blocks += [nn.Conv2d(32, levels, 1)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)


def load_curves(trace: Path, tag: str, split: str, route: str):
    out = trace / "spatial" / tag
    xs, qs, ids = [], [], []
    for mp in sorted(out.glob("maps_*.pt")):
        start = int(mp.stem.split("_")[1])
        pack = torch.load(mp, weights_only=True)
        src = torch.load(trace / "spatial/trajectory_information" / f"{split}_{start:03d}.pt", weights_only=True)
        levels = pack["levels"]
        xs.append(src["views"][route]["x"])
        qs.append(torch.stack([pack["responses"][route][t] for t in levels], 1).squeeze(2))
        ids.extend(pack["ids"])
    return torch.cat(xs), torch.cat(qs), ids, levels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--train-tag", default="noise_scale_train")
    p.add_argument("--test-tag", default="noise_scale_mechanism")
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--seed", type=int, default=6101)
    p.add_argument("--tag", default="clean_curve_predictor")
    args = p.parse_args()
    trace = args.trace.resolve()
    x, target, ids, levels = load_curves(trace, args.train_tag, "train", "clean")
    x = features(x)
    stats = (x.mean((0, 2, 3), keepdim=True), x.std((0, 2, 3), keepdim=True).clamp_min(1e-5))
    target_stats = (target.mean((0, 2, 3), keepdim=True), target.std((0, 2, 3), keepdim=True).clamp_min(1e-5))
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    model = CurveNet(len(levels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.0002)
    rng = torch.Generator().manual_seed(args.seed)
    xf = ((x - stats[0]) / stats[1]).to(device)
    yt = ((target - target_stats[0]) / target_stats[1]).to(device)
    losses = []
    start = time.monotonic()
    for step in range(args.steps):
        ix = torch.randint(len(xf), (24,), generator=rng)
        pred = model(xf[ix])
        loss = (pred - yt[ix]).square().mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        losses.append(float(loss.detach()))
        if step == 0 or (step + 1) % 500 == 0 or step + 1 == args.steps:
            print({"step": step + 1, "loss": sum(losses) / len(losses), "seconds": round(time.monotonic() - start, 1)}, flush=True)
            losses.clear()

    out = trace / "spatial" / args.tag
    out.mkdir(exist_ok=False)
    torch.save({"state_dict": model.state_dict(), "levels": levels, "feature_mean": stats[0].cpu(), "feature_std": stats[1].cpu(), "target_mean": target_stats[0].cpu(), "target_std": target_stats[1].cpu(), "seed": args.seed, "steps": args.steps}, out / "model.pt")
    (out / "protocol.json").write_text(json.dumps({"fit": "clean train only", "train_count": len(ids), "levels": levels, "seed": args.seed}, indent=2), encoding="utf8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
