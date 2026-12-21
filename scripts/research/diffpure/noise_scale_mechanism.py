"""Probe whether attack-induced diffusion responses separate across noise levels.

This is an offline paired diagnostic. Clean images are used only to construct
the response difference for analysis. It is not an inference-time purifier.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.models import upstream
from advpur.common.models.diffusion import load_diffusion
from advpur.research.diffpure.bias_bands import radial_dct


def long_band(value: torch.Tensor) -> torch.Tensor:
    """Keep spatial wavelengths of roughly 32 pixels and longer at 32x32."""
    return radial_dct(value, high=1 / 8)


def rms(value: torch.Tensor) -> torch.Tensor:
    return value.flatten(1).square().mean(1).sqrt()


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = a.flatten(1).double(), b.flatten(1).double()
    return F.cosine_similarity(a, b, dim=1, eps=1e-12).cpu()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, help="paired_trace_v1 directory")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--tag", default="noise_scale_mechanism")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--levels", type=int, nargs="+", default=[39, 79, 119, 159, 179])
    args = parser.parse_args()
    trace = args.trace.resolve()
    main_root = trace.parents[3]
    # Source dependencies are pinned and checked out in the main repository,
    # while this experiment is developed in an isolated clean worktree.
    upstream.ROOT = main_root
    meta = json.loads((trace / "metadata.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    # This script lives in a clean Git worktree while the local checkpoint and
    # trace live in the user's main working directory.
    cfg["diffusion"]["checkpoint"] = str(Path(cfg["diffusion"]["checkpoint"]).resolve())
    classifier_path = Path(cfg["paths"]["base_classifier"])
    if not classifier_path.is_absolute():
        classifier_path = main_root / classifier_path
    cfg["paths"]["base_classifier"] = str(classifier_path.resolve())
    max_count = {"train": 320, "val": 100, "test": 200}[args.split]
    if not 1 <= args.count <= max_count:
        parser.error(f"count must be between 1 and {max_count} for {args.split}")
    if any(t < 1 or t >= 180 for t in args.levels):
        parser.error("levels must be in [1, 179]")

    device = torch.device("cuda")
    torch.set_num_threads(3)
    model, process, model_info = load_diffusion(cfg, device)
    if model_info["sha256"] != meta["checkpoint"]:
        raise RuntimeError("Diffusion checkpoint differs from the trajectory metadata")
    ema = torch.as_tensor(process.alphas_cumprod, device=device)
    rng = torch.Generator(device=device).manual_seed(20261221)
    out = trace / "spatial" / args.tag
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "purpose": "offline paired mechanism diagnostic, not purifier evaluation",
        "count": args.count,
        "split": args.split,
        "ids": [],
        "levels": args.levels,
        "batch_size": args.batch_size,
        "noise_seed": 20261221,
        "checkpoint_sha256": model_info["sha256"],
        "source_metadata_sha256": file_hash(trace / "metadata.json"),
        "trace_hashes": {},
        "attack_source": "old-classifier PGD-10 paired training data" if args.split != "test" else "fixed PGD-20 and AutoAttack cache represented in paired trajectory",
        "input_norm": "display-domain Linf 8/255",
        "response": "antithetic mean of y - one-step predicted x0, converted to 0-255 and long-band projected",
        "paired_signal": "response(adv) - response(clean), for offline analysis only",
    }
    rows: list[dict] = []
    started = time.monotonic()
    offset = 0
    trajectory = trace / "spatial/trajectory_information"
    for path in sorted(trajectory.glob(f"{args.split}_[0-9][0-9][0-9].pt")):
        start_idx = int(path.stem.split("_")[1])
        if start_idx >= args.count:
            break
        clean_path = path
        clean_pack = torch.load(path, weights_only=True)
        ids = list(clean_pack["ids"])
        attack_keys = ("pgd", "autoattack") if args.split == "test" else ("pgd10",)
        if not {"clean", *attack_keys}.issubset(clean_pack["views"]):
            raise RuntimeError(f"Trajectory batch lacks required views: {path}")
        if len(ids) != clean_pack["views"]["clean"]["x"].shape[0]:
            raise RuntimeError(f"Mismatched sample IDs at batch {start_idx}")
        keep = min(args.batch_size, args.count - offset, len(ids))
        if keep <= 0:
            break
        protocol["ids"].extend(ids[:keep])
        x = clean_pack["views"]["clean"]["x"][:keep].to(device)
        advs = {
            ("pgd20" if args.split == "test" else "pgd10"):
                clean_pack["views"]["pgd" if args.split == "test" else "pgd10"]["x"][:keep].to(device)
        }
        if args.split == "test":
            advs["autoattack"] = clean_pack["views"]["autoattack"]["x"][:keep].to(device)
        protocol["trace_hashes"][str(start_idx)] = {"trajectory": file_hash(clean_path)}
        noise = torch.randn(x.shape, generator=rng, device=device)
        paired_responses: dict[str, dict[int, torch.Tensor]] = {
            name: {} for name in ("clean", *advs)
        }
        for level in args.levels:
            alpha = ema[level]
            # Store the antithetic average. For each route and t, the only
            # difference between +n and -n is the sign of sampler noise.
            route_responses = {}
            tick = torch.full((keep,), level, dtype=torch.long, device=device)
            for name, image in {"clean": x, **advs}.items():
                pair = []
                for signed_noise in (noise, -noise):
                    state = process.q_sample(2 * image - 1, tick, noise=signed_noise)
                    eps = model(state, tick)[:, :1]
                    estimate = 0.5 + 0.5 * (
                        state - torch.sqrt(1 - alpha) * eps
                    ) / torch.sqrt(alpha)
                    response = (image - estimate) * 255
                    response = long_band(F.avg_pool2d(response, 4))
                    pair.append(response)
                route_responses[name] = (pair[0] + pair[1]) * 0.5
                paired_responses[name][level] = route_responses[name].cpu()

            delta = {
                name: long_band(F.avg_pool2d((image - x) * 255, 4))
                for name, image in advs.items()
            }
            for name in advs:
                q_clean, q_attack = route_responses["clean"], route_responses[name]
                diff = q_attack - q_clean
                for i, sample in enumerate(ids[:keep]):
                    rows.append(
                        {
                            "sample": sample,
                            "attack": name,
                            "level": level,
                            "clean_response_rms": float(rms(q_clean[i : i + 1])[0]),
                            "attack_response_rms": float(rms(q_attack[i : i + 1])[0]),
                            "paired_response_rms": float(rms(diff[i : i + 1])[0]),
                            "input_delta_rms": float(rms(delta[name][i : i + 1])[0]),
                            "paired_vs_input_cosine": float(cosine(diff[i : i + 1], delta[name][i : i + 1])[0]),
                            "paired_vs_clean_cosine": float(cosine(diff[i : i + 1], q_clean[i : i + 1])[0]),
                        }
                    )
        torch.save(
            {"ids": ids[:keep], "levels": args.levels, "responses": paired_responses},
            out / f"maps_{start_idx:03d}.pt",
        )
        offset += keep
        print(f"{offset}/{args.count} batches, {time.monotonic() - started:.1f}s", flush=True)

    if offset != args.count:
        raise RuntimeError(f"Only processed {offset} rows, expected {args.count}")
    with (out / "per_image.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} rows in {out}", flush=True)


if __name__ == "__main__":
    main()
