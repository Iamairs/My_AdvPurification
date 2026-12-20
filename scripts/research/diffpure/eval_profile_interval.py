"""Evaluate contrast interval projection on saved paired purification outputs."""

import argparse
import csv
import json

import torch
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import make_dataset
from advpur.common.models.classifier import load_classifier
from advpur.research.diffpure.aspect_profile import match_energy, profile_update
from advpur.research.diffpure.profile_projection import ProfileTangent, protect_shape
from advpur.research.diffpure.profile_interval import (
    BIN_EDGES,
    bounded_profile,
    empirical_profile,
    profile,
    profile_feedback,
)

from aspect_bias import descriptors
from decompose_bias import saved
from eval_bias import load_models


def margin(logits, labels):
    other = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf)
    return logits.gather(1, labels[:, None]).squeeze(1) - other.max(1).values


def raw_references(root, data, ids):
    with (root / "spatial/raw_aspect_all.csv").open(encoding="utf8") as f:
        candidates = {
            r["sample"]: r["near"]
            for r in csv.DictReader(f)
            if r["feature"] == "bright" and r["input"] == "pgd" and r["sample"] in ids
        }
    by_id = {row["output"]: i for i, row in enumerate(data.records)}
    return {
        sid: descriptors(data[by_id[near]][0][None]) for sid, near in candidates.items()
    }


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("tag")
    p.add_argument("--projection", action="store_true")
    args = p.parse_args()
    root = ROOT / args.trace
    out = root / "spatial"
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    protocol = json.loads((out / args.tag / "protocol.json").read_text(encoding="utf8"))
    config = meta["config"]
    device = torch.device("cpu")
    torch.set_num_threads(3)
    classifier, ci = load_classifier(
        config["paths"]["base_classifier"], device, expected_classes=meta["classes"]
    )
    assert ci["sha256"] == protocol["classifier"] == meta["cache"]["classifier_sha256"]
    model = load_models(root, device, include_mixed=True)["anchor_mean"]
    anchor_file = out / "anchor_mean/bias.pt"
    if "anchor_mean" in protocol.get("field_models", {}):
        assert protocol["field_models"]["anchor_mean"] == file_hash(anchor_file)
    fit_path = out / "profile_interval.json"
    calibration = json.loads(fit_path.read_text(encoding="utf8"))
    anchor_meta = json.loads(
        (out / "anchor_mean/train.json").read_text(encoding="utf8")
    )
    assert (
        calibration["edges"] == list(BIN_EDGES)
        and calibration["train"] == anchor_meta["train"]
    )
    assert calibration["pair_hash"] == anchor_meta["pair_hash"]
    count = protocol["n"]
    ids = [
        sid for i in range(0, count, 10) for sid in saved(root, args.tag, i, "clean")[0]
    ]
    assert len(ids) == count == len(set(ids))
    data = make_dataset(config, "test")
    refs = raw_references(root, data, set(ids))
    rows = []
    for i in range(0, count, 10):
        keys, x, _ = saved(root, args.tag, i, "clean")
        x_profile = profile(x)
        props = descriptors(x)
        labels = torch.tensor([meta["classes"].index(k.split("/")[1]) for k in keys])
        for src in ("clean", "pgd", "autoattack"):
            other, o, z = saved(root, args.tag, i, src)
            assert keys == other and (o - x).abs().max() <= 8 / 255 + 2e-6
            estimate = (z - 2 * model(o)).clamp(0, 1)
            old = profile_update(o, estimate)
            p0, p1 = profile(o), profile(estimate)
            torch.testing.assert_close(profile_feedback(estimate, p0), old)
            lo, hi = empirical_profile(o, calibration)
            cl, ch = bounded_profile(o, 8 / 255)
            assert torch.all(
                (x_profile >= cl - 1e-6) & (x_profile <= ch + 1e-6)
            ), "valid clean profile escaped the analytic interval"
            # Use the nearest allowable profile, so no correction is made inside the interval.
            emp = profile_feedback(estimate, torch.maximum(lo, torch.minimum(p1, hi)))
            cert = profile_feedback(estimate, torch.maximum(cl, torch.minimum(p1, ch)))
            changes = {
                "anchor": torch.zeros_like(old),
                "profile": old,
                "empirical": emp,
                "emp_equal_rms": match_energy(old, emp),
                "bounded": cert,
                "bounded_equal_rms": match_energy(old, cert),
            }

            def fractions(low, high, xp):
                return (
                    ((xp >= low - 1e-6) & (xp <= high + 1e-6)).float().mean((1, 2, 3))
                )

            coverage = {
                "coverage_emp": fractions(lo, hi, x_profile),
                "coverage_cert": fractions(cl, ch, x_profile),
                "inside_emp": fractions(lo, hi, p1),
                "inside_cert": fractions(cl, ch, p1),
                "width_emp": (hi - lo).mean((1, 2, 3)) * 255,
                "width_cert": (ch - cl).mean((1, 2, 3)) * 255,
            }
            if args.projection:
                base = z.clamp(0, 1)
                raw_edit = estimate - base
                protected = protect_shape(base, raw_edit).clamp(-16 / 255, 16 / 255)
                # Express both outputs relative to the shared classification baseline 'estimate'.
                changes["project_shape"] = (base + protected).clamp(0, 1) - estimate
                changes["project_equal_rms"] = (
                    base + match_energy(raw_edit, protected)
                ).clamp(0, 1) - estimate
                t = ProfileTangent(base)
                coverage.update(
                    shape_edit_original=t.call(raw_edit).flatten(1).norm(dim=1),
                    shape_edit_projected=t.call(protected).flatten(1).norm(dim=1),
                )
            inputs = [z.clamp(0, 1)] + [
                (estimate + v).clamp(0, 1) for v in changes.values()
            ]
            logits = classifier(torch.cat(inputs)).view(len(inputs), len(o), -1)
            for name, image, logit in zip(["sde", *changes], inputs, logits):
                f = descriptors(image)
                quality = margin(logit, labels)
                pred = logit.argmax(1)
                edit = (image - estimate).square().mean((1, 2, 3)).sqrt() * 255
                for j, sid in enumerate(keys):
                    rows.append(
                        dict(
                            sample=sid,
                            source=src,
                            method=name,
                            label=labels[j].item(),
                            pred=pred[j].item(),
                            true_margin=quality[j].item(),
                            edit_rms=edit[j].item(),
                            own_bright=(f["bright"][j] @ props["bright"][j]).item(),
                            own_dark=(f["dark"][j] @ props["dark"][j]).item(),
                            near_bright=(
                                (f["bright"][j] @ refs[sid]["bright"][0]).item()
                                if sid in refs
                                else ""
                            ),
                            near_dark=(
                                (f["dark"][j] @ refs[sid]["dark"][0]).item()
                                if sid in refs
                                else ""
                            ),
                            **{k: s[j].item() for k, s in coverage.items()},
                        )
                    )
    suffix = "_profile_projection" if args.projection else "_profile_interval"
    with (out / f"{args.tag}{suffix}.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"{args.tag}{suffix}.protocol.json").write_text(
        json.dumps(
            dict(
                classifier=ci["sha256"],
                anchor=file_hash(anchor_file),
                calibration=file_hash(fit_path),
                inference=file_hash(out / args.tag / "protocol.json"),
                n=count,
                near_refs=len(refs),
                epsilon=8 / 255,
                gain=0.5,
                cap=4 / 255,
                projection=(
                    dict(scale=1 / 1024, iterations=12, cap=16 / 255)
                    if args.projection
                    else None
                ),
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
