"""Replay the initial forward corruption only; DDIM later states do not share this target."""

import argparse
import json
import math
import time

import torch
from torch.nn import functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.models.diffusion import load_diffusion


def gap(y, state, noise, prediction, alpha):
    """Raw epsilon residual in [0,1] image units, before clipping the estimate."""
    scale = 0.5 * math.sqrt((1 - alpha) / alpha)
    raw = scale * (prediction - noise)
    unbounded = 0.5 + 0.5 * (state - math.sqrt(1 - alpha) * prediction) / math.sqrt(
        alpha
    )
    torch.testing.assert_close(y - raw, unbounded, atol=5e-7, rtol=1e-6)
    return raw, unbounded.clamp(0, 1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    root = ROOT / args.trace
    parent = root / "spatial/trajectory_information"
    out = root / "spatial/noise_gap"
    out.mkdir(exist_ok=True)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    cfg = meta["config"]
    protocol = json.loads((parent / "protocol.json").read_text(encoding="utf8"))
    torch.set_num_threads(3)
    device = torch.device("cuda")
    model, process, info = load_diffusion(cfg, device)
    assert protocol["checkpoint"] == info["sha256"] == meta["checkpoint"]
    assert (
        process.model_mean_type.name == "EPSILON"
        and not cfg["diffusion"]["model"]["rescale_timesteps"]
    )
    assert protocol["picks"][0] == 1 and protocol["ticks"][0] == 179
    alpha = float(process.alphas_cumprod[179])
    settings = dict(
        parent=file_hash(parent / "protocol.json"),
        ema=info["sha256"],
        alpha=alpha,
        scale=math.sqrt((1 - alpha) / alpha) / 2,
        tick=179,
    )
    started = time.monotonic()
    worst = 0
    for split in ("train", "val", "test"):
        ids = protocol[split]["ids"]
        rng = torch.Generator(device=device).manual_seed(protocol[split]["seed"])
        for j in range(0, len(ids), 10):
            path = parent / f"{split}_{j:03d}.pt"
            src = torch.load(path, weights_only=True)
            assert list(src["ids"]) == ids[j : j + 10]
            n = torch.randn(
                src["views"]["clean"]["x"].shape, generator=rng, device=device
            )
            torch.testing.assert_close(
                F.avg_pool2d(n, 4).cpu(), src["noise"], rtol=0, atol=0
            )
            t = torch.full((len(n),), 179, device=device, dtype=torch.long)
            fields = {}
            for key, view in src["views"].items():
                y = view["x"].to(device)
                state = process.q_sample(2 * y - 1, t, noise=n)
                eps = model(state, t)[:, :1]
                r, pred = gap(y, state, n, eps, alpha)
                err = (
                    (F.avg_pool2d(pred, 4).cpu() - view["frames"][:, :1])
                    .abs()
                    .max()
                    .item()
                )
                assert err < 2e-6, err
                worst = max(worst, err)
                fields[key] = r.cpu()
            torch.save(
                dict(ids=src["ids"], gap=fields, noise=n.cpu(), source=file_hash(path)),
                out / path.name,
            )
        print(split, len(ids), worst, round(time.monotonic() - started, 1), flush=True)
    settings["max_frame_error"] = worst
    (out / "replay.json").write_text(json.dumps(settings, indent=2), encoding="utf8")
    print(settings)


if __name__ == "__main__":
    main()
