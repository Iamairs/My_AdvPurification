"""Check whether correction preserves descriptor geometry across measured SAR looks."""

import argparse
import csv
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from advpur.common.config import ROOT
from advpur.common.data import make_dataset, source_manifest
from advpur.research.diffpure.bias import box
from advpur.research.diffpure.aspect_profile import profile_update, restore_contrast
from advpur.common.models.classifier import load_classifier

from decompose_bias import saved
from eval_bias import load_models


def metadata(record, raw_root):
    with (raw_root / record["source"]).open("rb") as source:
        header = (
            source.read(4096)
            .split(b"[EndofPhoenixHeader]", 1)[0]
            .decode("ascii", errors="replace")
        )

    def value(key):
        hit = re.search(rf"^{key}=\s*([^\r\n]+)", header, re.MULTILINE)
        if hit is None:
            raise ValueError(f"{key} missing in {record['source']}")
        return hit[1].strip()

    assert value("TargetSerNum").lower() == record["target_serial"].lower()
    assert value("ParentScene").lower() == record["parent_scene"].lower()
    assert float(value("DesiredDepression")) == float(record["depression_degrees"])
    return float(value("TargetAz")) % 360


def distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def descriptors(x):
    contrast = box(x, 5) - box(x, 17)
    window = (slice(None), slice(None), slice(16, 112), slice(16, 112))
    parts = {}
    for label, sign in [("bright", 1), ("dark", -1)]:
        map_ = F.avg_pool2d((contrast[window] * sign).clamp_min(0), 8)
        parts[label] = F.normalize(map_.flatten(1), dim=1)
    crop = x[window].flatten(1)
    parts["pixels"] = F.normalize(crop - crop.mean(1, keepdim=True), dim=1)
    return parts


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("tag")
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    root = ROOT / args.trace
    tag = args.tag
    run = root / "spatial" / tag
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf8"))
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    torch.set_num_threads(3)
    dataset = make_dataset(config, "test")
    raw_root = Path(source_manifest(dataset)["raw_root"])
    n = protocol["n"]
    by_id = {r["output"]: (i, r) for i, r in enumerate(dataset.records)}
    test_ids = [
        sid for start in range(0, n, 10) for sid in saved(root, tag, start, "clean")[0]
    ]
    assert len(test_ids) == n and len(set(test_ids)) == n
    catalog = {}
    angle = {}
    scenes = {}
    for sid, (_, rec) in by_id.items():
        az = metadata(rec, raw_root)
        angle[sid] = az
        key = (rec["class"], rec["target_serial"], rec["depression_degrees"])
        catalog.setdefault(key, []).append(sid)
        members = scenes.setdefault(key, set())
        assert rec["parent_scene"] not in members
        members.add(rec["parent_scene"])
    held = set(test_ids)
    pairs = {}
    for sid in test_ids:
        _, rec = by_id[sid]
        matches = catalog[rec["class"], rec["target_serial"], rec["depression_degrees"]]
        candidates = sorted(
            (distance(angle[sid], angle[other]), other)
            for other in matches
            if other not in held
        )
        neighbors = [rec for rec in candidates if 0.05 <= rec[0] <= 5]
        different = [rec for rec in candidates if 80 <= rec[0] <= 100]
        if neighbors and different:
            pairs[sid] = neighbors[0], min(different, key=lambda rec: abs(rec[0] - 90))
    refs = {
        sid: descriptors(dataset[by_id[sid][0]][0][None])
        for pair in pairs.values()
        for _, sid in pair
    }
    estimator = load_models(root, torch.device("cpu"), include_mixed=True)[
        "anchor_mean"
    ]
    rows = []
    if args.restore:
        classifier, ci = load_classifier(
            config["paths"]["base_classifier"], "cpu", expected_classes=dataset.classes
        )
        assert ci["sha256"] == protocol["classifier"]
    for start in range(0, n, 10):
        ids, x, _ = saved(root, tag, start, "clean")
        raw_descriptor = descriptors(x)
        for source in ("clean", "pgd", "autoattack"):
            keys, original, purified = saved(root, tag, start, source)
            assert keys == ids
            corrected = (purified - 2 * estimator(original)).clamp(0, 1)
            variants = [
                ("raw", original),
                ("sde", purified.clamp(0, 1)),
                ("corrected", corrected),
            ]
            if args.restore:
                update = profile_update(original, corrected)
                for mode in ("profile", "shifted", "detail"):
                    variants.append(
                        (mode, restore_contrast(original, corrected, update, mode))
                    )
            for method, image in variants:
                desc = descriptors(image)
                predictions = (
                    classifier(image).argmax(1).tolist()
                    if args.restore
                    else [-1] * len(ids)
                )
                for j, sid in enumerate(ids):
                    if sid not in pairs:
                        continue
                    (near_angle, near), (far_angle, far) = pairs[sid]
                    assert 0.05 <= near_angle <= 5 and 80 <= far_angle <= 100
                    for feature, f in desc.items():
                        rows.append(
                            dict(
                                sample=sid,
                                az=angle[sid],
                                relative_near_deg=near_angle,
                                relative_far_deg=far_angle,
                                near=near,
                                far=far,
                                source=source,
                                method=method,
                                feature=feature,
                                pred=predictions[j],
                                label=meta["classes"].index(sid.split("/")[1]),
                                own_sim=float(f[j] @ raw_descriptor[feature][j]),
                                near_sim=float(f[j] @ refs[near][feature][0]),
                                far_sim=float(f[j] @ refs[far][feature][0]),
                            )
                        )
    assert rows
    suffix = "_restore" if args.restore else ""
    with (root / "spatial" / f"{tag}_aspect{suffix}.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(pairs)}/{n} matched to independently acquired same-vehicle views.")


if __name__ == "__main__":
    main()
