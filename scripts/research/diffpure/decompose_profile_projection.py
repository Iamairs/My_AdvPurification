"""Explain projection failures by separating real paired residual and estimated edits."""

import argparse
import csv
import json

import torch

from advpur.common.config import ROOT
from advpur.research.diffpure.aspect_profile import match_energy
from advpur.research.diffpure.bias import box
from advpur.research.diffpure.profile_projection import protect_shape

from decompose_bias import saved
from eval_bias import load_models


def energy(x):
    return x.flatten(1).square().sum(1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("tag")
    a = p.parse_args()
    root = ROOT / a.trace
    branch = root / "spatial"
    cfg = json.loads((branch / a.tag / "protocol.json").read_text(encoding="utf8"))
    torch.set_num_threads(3)
    model = load_models(root, torch.device("cpu"), include_mixed=True)["anchor_mean"]
    n = cfg["n"]
    rows = []
    for i in range(0, n, 10):
        ids, x, zc = saved(root, a.tag, i, "clean")
        x0 = zc.clamp(0, 1)
        xc = (zc - 2 * model(x)).clamp(0, 1)
        d0 = xc - x0
        dp = protect_shape(x0, d0).clamp(-16 / 255, 16 / 255)
        x1 = (x0 + dp).clamp(0, 1)
        xm = (x0 + match_energy(d0, dp)).clamp(0, 1)
        for source in ("pgd", "autoattack"):
            check, o, za = saved(root, a.tag, i, source)
            assert check == ids
            y0 = za.clamp(0, 1)
            yc = (za - 2 * model(o)).clamp(0, 1)
            delta = yc - y0
            projected = protect_shape(y0, delta).clamp(-16 / 255, 16 / 255)
            y1 = (y0 + projected).clamp(0, 1)
            ym = (y0 + match_energy(delta, projected)).clamp(0, 1)
            gap = box(y0 - x0, 9)
            original = energy(gap).clamp_min(1e-10)
            kept = box((y1 - y0) - (x1 - x0), 9)
            removed = box((yc - y1) - (xc - x1), 9)
            erased = {
                "projected": kept,
                "rejected": removed,
                "anchor": kept + removed,
                "equal_rms": box((ym - y0) - (xm - x0), 9),
            }
            for method, change in erased.items():
                proj = -(gap * change).flatten(1).sum(1) / original
                fraction = (energy(gap + change) / original).sqrt()
                for j, key in enumerate(ids):
                    rows.append(
                        dict(
                            sample=key,
                            source=source,
                            method=method,
                            along=proj[j].item(),
                            remaining=fraction[j].item(),
                        )
                    )
    with (branch / f"{a.tag}_projection_decomposition.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
