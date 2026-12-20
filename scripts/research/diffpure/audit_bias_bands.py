"""Attribute fixed-cache recovery to orthogonal ranges of an existing correction."""

import argparse
import csv
import json
import torch

from advpur.common.config import ROOT
from advpur.common.data import make_dataset, source_manifest
from advpur.research.diffpure.bias_bands import (
    radial_dct,
    fourier_annulus,
    protect_medium,
)
from advpur.research.diffpure.profile_projection import ProfileTangent
from advpur.common.artifacts import file_hash
from advpur.research.diffpure.bias import Bias
from pathlib import Path
from context_scale_audit import spacings
from aspect_bias import descriptors
from eval_profile_interval import raw_references
from advpur.common.models.classifier import load_classifier
from advpur.research.diffpure.bias import box
from decompose_bias import saved
from eval_bias import load_models


def split_bands(x):
    h, w = x.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=x.device)[None, :]
    radius = (fy.square() + fx.square()).sqrt()
    masks = {
        "dc": radius == 0,
        "long": (radius > 0) & (radius <= 1 / 32),
        "mid": (radius > 1 / 32) & (radius <= 1 / 8),
        "short": radius > 1 / 8,
    }
    spectrum = torch.fft.rfft2(x)
    return {
        key: torch.fft.irfft2(spectrum * mask, s=(h, w)) for key, mask in masks.items()
    }


def l2(x):
    return x.flatten(1).norm(dim=1)


def align(part, target):
    a = part.flatten(1)
    d = target.flatten(1)
    dot = (a * d).sum(1)
    mag = (a.norm(dim=1) * d.norm(dim=1)).clamp_min(1e-12)
    return dot / mag, dot / d.square().sum(1).clamp_min(1e-12)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("tag")
    p.add_argument("--trained-steps", type=int, default=0)
    p.add_argument("--protect-mid", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace
    folder = root / "spatial"
    cfg = json.loads((folder / args.tag / "protocol.json").read_text(encoding="utf8"))
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    torch.set_num_threads(4)
    models = load_models(root, torch.device("cpu"), include_mixed=True)
    field = models["anchor_mean"]
    learned = {}
    file = None
    if args.trained_steps:
        file = folder / f"long_band_anchor_{args.trained_steps}" / "last.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)
        assert state["step"] == args.trained_steps
        assert state["settings"]["anchor"] == file_hash(folder / "anchor_mean/bias.pt")
        learned = torch.nn.ModuleDict(
            dict(pixel=Bias(False), physical=Bias(False))
        ).eval()
        learned.load_state_dict(state["models"])
    clf, ci = load_classifier(
        meta["config"]["paths"]["base_classifier"],
        "cpu",
        expected_classes=meta["classes"],
    )
    assert ci["sha256"] == cfg["classifier"]
    dataset = make_dataset(meta["config"], "test")
    records = {r["output"]: r for r in dataset.records}
    raw = Path(source_manifest(dataset)["raw_root"])
    sample_ids = [
        key
        for start in range(0, cfg["n"], 10)
        for key in saved(root, args.tag, start, "clean")[0]
    ]
    assert len(sample_ids) == cfg["n"] == len(set(sample_ids))
    if "ids" in cfg:
        assert list(cfg["ids"]) == sample_ids
    refs = raw_references(root, dataset, set(sample_ids))
    rows = []
    for i in range(0, cfg["n"], 10):
        ids, x, a = saved(root, args.tag, i, "clean")
        clean_field = 2 * field(x)
        spacing = x.new_tensor([spacings(records[key], raw) / 1000 for key in ids])
        geometry = descriptors(x)
        y = torch.tensor([meta["classes"].index(key.split("/")[1]) for key in ids])
        for source in ("clean", "pgd", "autoattack"):
            other, v, b = saved(root, args.tag, i, source)
            assert ids == other
            c = 2 * field(v)
            bands = split_bands(c)
            torch.testing.assert_close(sum(bands.values()), c, atol=1e-6, rtol=1e-5)
            diff = b - a
            residual = split_bands(diff)
            response = split_bands(c - clean_field)
            limit = torch.minimum(l2(bands["long"]), l2(bands["mid"]))
            # Use equal amplitude for adjacent bands by shrinking the stronger.
            matched = {
                f"energy_{name}": bands[name]
                * (limit / l2(bands[name]).clamp_min(1e-12))[:, None, None, None]
                for name in ("long", "mid")
            }
            variants = {"base": (b.clamp(0, 1)), "full": (b - c).clamp(0, 1)}
            for name, bc in bands.items():
                variants["only_" + name] = (b - bc).clamp(0, 1)
                variants["without_" + name] = (b - c + bc).clamp(0, 1)
            variants.update({key: (b - ed).clamp(0, 1) for key, ed in matched.items()})
            variants["without_dc_long"] = (b - c + bands["dc"] + bands["long"]).clamp(
                0, 1
            )
            variants["only_dc_long"] = (b - bands["dc"] - bands["long"]).clamp(0, 1)
            variants["zero_dc_short"] = (b - bands["long"] - bands["mid"]).clamp(0, 1)
            pixel = radial_dct(c, high=1 / 32)
            physical = radial_dct(c, high=spacing / 8)
            bounds = torch.minimum(l2(pixel), l2(physical))
            for name, delta in (("dct_pixel", pixel), ("dct_physical", physical)):
                variants[name] = (b - delta).clamp(0, 1)
                equal = (
                    delta * (bounds / l2(delta).clamp_min(1e-12))[:, None, None, None]
                )
                variants[name + "_matched"] = (b - equal).clamp(0, 1)
            extra = {}
            for name, net in learned.items():
                lo = 1 / 32 if name == "pixel" else spacing / 8
                hi = 1 / 8 if name == "pixel" else spacing / 2
                old_long = radial_dct(c, high=lo)
                old_mid = radial_dct(c, high=hi) - old_long
                correction = radial_dct(2 * net(v), high=lo)
                dc_cap = (l2(old_long) / l2(correction).clamp_min(1e-12))[
                    :, None, None, None
                ]
                variants[f"dct_{name}_with_mid"] = (b - old_long - old_mid).clamp(0, 1)
                variants[f"learned_{name}"] = (b - correction).clamp(0, 1)
                variants[f"learned_{name}_with_mid"] = (b - correction - old_mid).clamp(
                    0, 1
                )
                variants[f"learned_{name}_norm_with_mid"] = (
                    b - correction * dc_cap - old_mid
                ).clamp(0, 1)
                if name == "pixel" and args.protect_mid:
                    foundation = b - correction
                    projected = protect_medium(
                        foundation.clamp(0, 1), -old_mid, finite_chip=True
                    )
                    reduced = (l2(projected) / l2(old_mid).clamp_min(1e-12))[
                        :, None, None, None
                    ]
                    variants["learned_pixel_protected_mid"] = (
                        foundation + projected
                    ).clamp(0, 1)
                    variants["learned_pixel_scaled_mid"] = (
                        foundation - reduced * old_mid
                    ).clamp(0, 1)
            if args.protect_mid:
                target = (b - bands["long"]).clamp(0, 1)
                # Build the update from the unclipped common image to match the full-band comparator.
                edit = -bands["mid"]
                project = fourier_annulus(edit, 1 / 32, 1 / 8)
                protected = protect_medium(target, edit)
                torch.testing.assert_close(
                    project(protected), protected, atol=1e-6, rtol=1e-4
                )
                scale = (l2(protected) / l2(edit).clamp_min(1e-12))[:, None, None, None]
                variants["protected_mid"] = (b - bands["long"] + protected).clamp(0, 1)
                variants["norm_mid"] = (b - bands["long"] + edit * scale).clamp(0, 1)
                op = ProfileTangent(target)
                extra["projection_original"] = l2(op.call(edit))
                extra["projection_protected"] = l2(op.call(protected))
            pred = torch.cat(
                [clf(image) for image in torch.cat(tuple(variants.values())).split(32)]
            ).view(len(variants), len(ids), -1)
            yp = pred.argmax(2)
            values = extra
            metrics = (
                "base",
                "full",
                "only_long",
                "zero_dc_short",
                "dct_pixel",
                "dct_physical",
                "dct_pixel_matched",
                "dct_physical_matched",
            )
            metrics += tuple(
                name
                for name in variants
                if name.startswith("learned_")
                or name.endswith("_with_mid")
                and name not in metrics
            )
            if args.protect_mid:
                metrics += ("protected_mid", "norm_mid")
            for mode in dict.fromkeys(metrics):
                props = descriptors(variants[mode])
                for metric, ref in geometry.items():
                    values[mode + "_own_" + metric] = (props[metric] * ref).sum(1)
                values[mode + "_edit_rms"] = (
                    l2(variants[mode] - variants["base"]) * 255 / b[0].numel() ** 0.5
                )
                for feature in ("bright", "dark"):
                    values[mode + "_near_" + feature] = [
                        (
                            float(props[feature][index] @ refs[key][feature][0])
                            if key in refs
                            else ""
                        )
                        for index, key in enumerate(ids)
                    ]
            values["effective_spacing"] = spacing
            for k, bc in bands.items():
                values["edit_rms_" + k] = l2(bc) * 255 / bc[0].numel() ** 0.5
                values["residual_rms_" + k] = (
                    l2(residual[k]) * 255 / bc[0].numel() ** 0.5
                )
                values["response_cos_" + k], values["response_along_" + k] = align(
                    response[k], residual[k]
                )
            for j, key in enumerate(ids):
                stat = {
                    name: (t[j].item() if torch.is_tensor(t) else t[j])
                    for name, t in values.items()
                }
                rows.append(
                    dict(
                        sample=key,
                        source=source,
                        label=y[j].item(),
                        **{name: yp[k, j].item() for k, name in enumerate(variants)},
                        **stat,
                    )
                )
    suffix = "_band_comparison" if file or args.protect_mid else "_bias_bands"
    target = folder / f"{args.tag}{suffix}.csv"
    with target.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    target.with_suffix(".protocol.json").write_text(
        json.dumps(
            dict(
                parent=file_hash(folder / args.tag / "protocol.json"),
                classifier=ci["sha256"],
                anchor=file_hash(folder / "anchor_mean/bias.pt"),
                trained=file_hash(file) if file else None,
                protected_mid=args.protect_mid,
                n=cfg["n"],
                near_references=len(refs),
                attention="matched image-level RMS before clipping",
                bins_pixels=[32, 8],
                physical_m=[8, 2],
                protect_lambda=1 / 1024,
                protect_iterations=12,
                output_methods=list(variants),
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
