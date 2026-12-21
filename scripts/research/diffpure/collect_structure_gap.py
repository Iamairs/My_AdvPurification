"""Repeat antithetic first predictions, then intervene only on clean display chips."""

import argparse
import json
import time

import torch
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.models.diffusion import load_diffusion
from collect_noise_gap import gap
from fit_noise_gap import protocol
from probe_trajectory_information import long, rms


def variants(x, rng):
    """Change texture inside 4x4 blocks while preserving each block's sum."""
    cells = F.pixel_unshuffle(x, 4)
    m = cells.mean(1, keepdim=True)
    order = torch.rand(cells.shape, generator=rng, device=x.device).argsort(1)
    # Transfer 25% of the range from the largest to lowest value in each cell.
    idx = cells.argsort(1)
    transfer = (cells.amax(1, keepdim=True) - cells.amin(1, keepdim=True)) * 0.25
    sparse = cells.clone()
    sparse.scatter_add_(1, idx[:, :1], transfer)
    sparse.scatter_add_(1, idx[:, -1:], -transfer)
    # Same whole-image L2 change, distributed over all cell fluctuations.
    factor = rms(cells - sparse) / rms(cells - m).clamp_min(1e-8)
    assert (factor <= 1).all()
    local = dict(
        shuffle=cells.gather(1, order),
        half=(cells + m) * 0.5,
        extremes=sparse,
        matched=cells + (m - cells) * factor[:, None, None, None],
    )
    for key, v in local.items():
        torch.testing.assert_close(v.mean(1, keepdim=True), m, atol=3e-7, rtol=0)
        yield key, F.pixel_shuffle(v, 4)
    # Attenuate broad contrast, keep details except at clipped pixels.
    yield "broad", (x - 0.25 * long(x)).clamp(0, 1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    root = ROOT / args.trace
    stage = root / "spatial"
    out = stage / "structure_gap"
    out.mkdir(exist_ok=True)
    proto, replay = protocol(stage / "noise_gap")
    cfg = json.loads((root / "metadata.json").read_text(encoding="utf8"))["config"]
    torch.set_num_threads(3)
    dev = torch.device("cuda")
    model, process, info = load_diffusion(cfg, dev)
    assert info["sha256"] == replay["ema"] and process.model_mean_type.name == "EPSILON"
    start = time.monotonic()
    settings = dict(
        parent=replay, repeat_seed=dict(train=971, val=972, test=973), shuffle_seed=1901
    )
    shuffle = torch.Generator(device=dev).manual_seed(settings["shuffle_seed"])
    for split, seed in settings["repeat_seed"].items():
        rng = torch.Generator(device=dev).manual_seed(seed)
        ids = proto[split]["ids"]
        for j in range(0, len(ids), 10):
            name = f"{split}_{j:03d}.pt"
            source = stage / "trajectory_information" / name
            src = torch.load(source, weights_only=True)
            cache = torch.load(stage / "noise_gap" / name, weights_only=True)
            assert cache["source"] == file_hash(source)
            assert cache["ids"] == src["ids"] and list(cache["ids"]) == ids[j : j + 10]
            n = cache["noise"].to(dev)
            alt = torch.randn(n.shape, generator=rng, device=dev)
            t = torch.full((len(n),), 179, device=dev, dtype=torch.long)

            def read(x, noise):
                state = process.q_sample(2 * x - 1, t, noise=noise)
                r, _ = gap(x, state, noise, model(state, t)[:, :1], replay["alpha"])
                return 255 * long(r)

            routes = {}
            for key, view in src["views"].items():
                y = view["x"].to(dev)
                pos = 255 * long(cache["gap"][key].to(dev))
                pair = (pos + read(y, -n)) / 2
                other = (read(y, alt) + read(y, -alt)) / 2
                if split == "test" and j == 0:
                    old = torch.load(
                        stage / "noise_gap" / f"example_{key}.pt", weights_only=True
                    )
                    torch.testing.assert_close(
                        old["signals"]["opposite"], pair.cpu(), atol=1e-5, rtol=0
                    )
                routes[key] = torch.cat(
                    [F.avg_pool2d(z, 4) for z in (pair, other)], 1
                ).cpu()
            edits = {}
            if split == "test":
                x = src["views"]["clean"]["x"].to(dev)
                for key, v in variants(x, shuffle):
                    response = (read(v, n) + read(v, -n)) / 2
                    edits[key] = dict(
                        before=255 * rms(v - x).cpu(),
                        broad=255 * rms(long(v - x)).cpu(),
                        response=F.avg_pool2d(response, 4).cpu(),
                        mean_change=255 * rms(F.avg_pool2d(v - x, 4)).cpu(),
                    )
            torch.save(
                dict(
                    ids=cache["ids"], routes=routes, edits=edits, source=cache["source"]
                ),
                out / name,
            )
            if (j + 10) % 100 == 0 or j + 10 == len(ids):
                print(split, j + 10, round(time.monotonic() - start, 1), flush=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
