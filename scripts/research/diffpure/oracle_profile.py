"""Offline experiment replacing the observed contrast reference with privileged clean references."""

import argparse
import csv
import json
import torch
import torch.nn.functional as F

from advpur.common.config import ROOT
from advpur.common.artifacts import file_hash
from advpur.common.data import make_dataset
from advpur.research.diffpure.view_reference import (
    ProfileReference,
    reference_features,
    trajectory_features,
)
from eval_profile_interval import raw_references
from advpur.common.models.classifier import load_classifier
from advpur.research.diffpure.aspect_profile import match_energy, profile_update
from advpur.research.diffpure.profile_interval import profile, profile_feedback
from aspect_bias import descriptors
from decompose_bias import saved
from eval_bias import load_models


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("tag")
    p.add_argument("--learned-steps", type=int, default=0)
    p.add_argument("--trajectory-steps", type=int, default=0)
    p.add_argument("--trajectory-per-class", type=int, default=24)
    a = p.parse_args()
    root = ROOT / a.trace
    folder = root / "spatial"
    cfg = json.loads((folder / a.tag / "protocol.json").read_text(encoding="utf8"))
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    torch.set_num_threads(3)
    dev = torch.device("cpu")
    clf, ci = load_classifier(
        meta["config"]["paths"]["base_classifier"],
        dev,
        expected_classes=meta["classes"],
    )
    assert ci["sha256"] == cfg["classifier"]
    estimator = load_models(root, dev, include_mixed=True)["anchor_mean"]
    n = cfg["n"]
    learned = {}
    fit_file = None
    if a.learned_steps:
        fit_file = folder / f"view_reference_{a.learned_steps}" / "last.pt"
        fit = torch.load(fit_file, map_location="cpu", weights_only=True)
        assert fit["step"] == a.learned_steps
        assert fit["protocol"]["anchor"] == file_hash(folder / "anchor_mean/bias.pt")
        learned = torch.nn.ModuleDict(
            {name: ProfileReference() for name in ("uniform", "multiview")}
        ).eval()
        learned.load_state_dict(fit["models"])
    trajectory = {}
    trajectory_file = None
    if a.trajectory_steps:
        trajectory_file = (
            folder
            / f"trajectory_reference_{a.trajectory_per_class}_{a.trajectory_steps}"
            / "last.pt"
        )
        trained = torch.load(trajectory_file, map_location="cpu", weights_only=True)
        provenance = trained["protocol"]
        assert trained["step"] == a.trajectory_steps
        assert provenance["anchor"] == file_hash(folder / "anchor_mean/bias.pt")
        assert provenance["pretrained"] == meta["checkpoint"]
        trajectory = torch.nn.ModuleDict(
            {k: ProfileReference(channels=7) for k in provenance["outputs"]}
        ).eval()
        trajectory.load_state_dict(trained["models"])
    all_ids = [
        sid for i in range(0, n, 10) for sid in saved(root, a.tag, i, "clean")[0]
    ]
    assert len(all_ids) == len(set(all_ids)) == n
    dataset = make_dataset(meta["config"], "test")
    near = raw_references(root, dataset, set(all_ids))
    rows = []
    for i in range(0, n, 10):
        ids, x, zc = saved(root, a.tag, i, "clean")
        z_clean = zc.clamp(0, 1)
        clean_corrected = (zc - 2 * estimator(x)).clamp(0, 1)
        targets = {
            "clean_image": profile(x),
            "clean_sde": profile(z_clean),
            "clean_corrected": profile(clean_corrected),
        }
        ref = descriptors(x)
        y = torch.tensor([meta["classes"].index(sid.split("/")[1]) for sid in ids])
        for source in ("clean", "pgd", "autoattack"):
            other, v, z = saved(root, a.tag, i, source)
            assert ids == other
            base = (z - 2 * estimator(v)).clamp(0, 1)
            ordinary = profile_update(v, base)
            methods = {"baseline": torch.zeros_like(ordinary), "observed": ordinary}
            adjusted = (v - 2 * estimator(v)).clamp(0, 1)
            pp, feats = reference_features(v, adjusted)
            native = profile(z.clamp(0, 1))
            clean = targets["clean_image"]
            measurable = dict(
                preadjusted=profile(adjusted),
                native_estimate=native,
                mixed_reference=0.5 * (profile(adjusted) + native),
                measured_bright_native_dark=torch.cat((pp[:, 0:1], native[:, 1:2]), 1),
                native_bright_measured_dark=torch.cat((native[:, 0:1], pp[:, 1:2]), 1),
            )
            paired = targets | {
                "oracle_bright": torch.cat((clean[:, 0:1], pp[:, 1:2]), 1),
                "oracle_dark": torch.cat((pp[:, 0:1], clean[:, 1:2]), 1),
            }
            for key, model in learned.items():
                measurable[key] = model(pp, feats)
            if trajectory:
                phi, context = trajectory_features(v, adjusted, z.clamp(0, 1))
                for key, module in trajectory.items():
                    measurable[key] = module(phi, context)
            profile_targets = (
                paired
                | measurable
                | {"observed": profile(v), "baseline": profile(base)}
            )
            ref_errors = {
                k: (
                    (val - targets["clean_image"]).square().flatten(1).mean(1).sqrt()
                    * 255
                ).tolist()
                for k, val in profile_targets.items()
            }
            sde_errors = {
                k: (
                    (v - targets["clean_sde"]).square().flatten(1).mean(1).sqrt() * 255
                ).tolist()
                for k, v in profile_targets.items()
            }
            for name, target in (paired | measurable).items():
                delta = profile_feedback(base, target)
                methods[name] = match_energy(delta, ordinary)
            images = [(base + d).clamp(0, 1) for d in methods.values()]
            logits = clf(torch.cat(images)).view(len(images), len(ids), -1)
            for name, img, logit in zip(methods, images, logits):
                desc = descriptors(img)
                pred = logit.argmax(1)
                margins = (
                    logit.gather(1, y[:, None]).squeeze(1)
                    - logit.masked_fill(F.one_hot(y, logit.shape[1]).bool(), -torch.inf)
                    .max(1)
                    .values
                )
                edits = (img - base).flatten(1).square().mean(1).sqrt() * 255
                for j, sid in enumerate(ids):
                    rows.append(
                        dict(
                            sample=sid,
                            source=source,
                            method=name,
                            label=y[j].item(),
                            pred=pred[j].item(),
                            margin=margins[j].item(),
                            own_dark=float(desc["dark"][j] @ ref["dark"][j]),
                            own_bright=float(desc["bright"][j] @ ref["bright"][j]),
                            edit_rms=edits[j].item(),
                            near_dark=(
                                float(desc["dark"][j] @ near[sid]["dark"][0])
                                if sid in near
                                else ""
                            ),
                            near_bright=(
                                float(desc["bright"][j] @ near[sid]["bright"][0])
                                if sid in near
                                else ""
                            ),
                            reference_error=ref_errors[name][j],
                            trajectory_reference_error=sde_errors[name][j],
                        )
                    )
    suffix = (
        "trajectory_reference"
        if trajectory_file
        else ("view_reference" if fit_file else "oracle_profile")
    )
    name = f"{a.tag}_{suffix}"
    with (folder / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (folder / f"{name}.protocol.json").write_text(
        json.dumps(
            dict(
                n=n,
                ids=all_ids,
                near=len(near),
                parent=file_hash(folder / a.tag / "protocol.json"),
                classifier=ci["sha256"],
                anchor=file_hash(folder / "anchor_mean/bias.pt"),
                learned=file_hash(fit_file) if fit_file else None,
                trajectory=file_hash(trajectory_file) if trajectory_file else None,
                gain=0.5,
                cap=4 / 255,
                norm_match="per image before output clipping relative to the existing observed edit",
                privileged=[
                    "clean_image",
                    "clean_sde",
                    "clean_corrected",
                    "oracle_bright",
                    "oracle_dark",
                ],
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
