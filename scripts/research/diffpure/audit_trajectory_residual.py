"""Measure whether a reference estimator cancels the true paired contrast residual."""

import argparse
import csv
import json
import torch

from advpur.common.config import ROOT
from advpur.research.diffpure.profile_interval import profile
from advpur.research.diffpure.view_reference import (
    ProfileReference,
    trajectory_features,
)

from decompose_bias import saved
from eval_bias import load_models


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("tag")
    args = p.parse_args()
    root = ROOT / args.trace
    folder = root / "spatial"
    proto = json.loads((folder / args.tag / "protocol.json").read_text(encoding="utf8"))
    anchor = load_models(root, torch.device("cpu"), include_mixed=True)["anchor_mean"]
    data = torch.load(
        folder / "trajectory_reference_24_1000/last.pt",
        map_location="cpu",
        weights_only=True,
    )
    head = ProfileReference(channels=7).eval()
    head.load_state_dict(
        {
            k.removeprefix("clean_trajectory_target."): v
            for k, v in data["models"].items()
            if k.startswith("clean_trajectory_target.")
        }
    )
    torch.set_num_threads(3)
    rows = []
    for j in range(0, proto["n"], 10):
        ids, _, clean = saved(root, args.tag, j, "clean")
        gold = profile(clean.clamp(0, 1))
        for source in ("pgd", "autoattack"):
            other, observed, out = saved(root, args.tag, j, source)
            assert ids == other
            native, features = trajectory_features(
                observed, (observed - 2 * anchor(observed)).clamp(0, 1), out.clamp(0, 1)
            )
            want = (gold - native).flatten(1)
            got = (head(native, features) - native).flatten(1)
            wnorm = want.norm(dim=1)
            gnorm = got.norm(dim=1)
            dot = (want * got).sum(1)
            top = want.abs().topk(want.shape[1] // 10).indices
            tw = want.gather(1, top)
            tg = got.gather(1, top)
            stats = dict(
                along=dot / wnorm.square().clamp_min(1e-12),
                align=dot / (wnorm * gnorm).clamp_min(1e-12),
                remaining=(want - got).norm(dim=1) / wnorm.clamp_min(1e-12),
                top_remaining=(tw - tg).norm(dim=1) / tw.norm(dim=1).clamp_min(1e-12),
            )
            for k, key in enumerate(ids):
                nonzero = bool(wnorm[k] > 1e-8)
                entries = {
                    name: value[k].item() if nonzero else ""
                    for name, value in stats.items()
                }
                rows.append(
                    dict(
                        sample=key,
                        source=source,
                        target_rms=(wnorm[k] * 255 / want.shape[1] ** 0.5).item(),
                        nonzero=int(nonzero),
                        **entries,
                    )
                )
    with (folder / f"{args.tag}_trajectory_alignment.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
