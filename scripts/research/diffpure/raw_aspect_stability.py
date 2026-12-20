"""Verify geometric descriptors on all test chips before using them as a constraint."""

import argparse
import csv
import json
from pathlib import Path

import torch

from advpur.common.config import ROOT
from advpur.common.data import make_dataset, source_manifest
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier

from aspect_bias import descriptors, distance, metadata


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    args = parser.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    torch.set_num_threads(3)
    cpu = torch.device("cpu")
    dataset = make_dataset(config, "test")
    raw = Path(source_manifest(dataset)["raw_root"])
    classifier, info = load_classifier(
        config["paths"]["base_classifier"], cpu, expected_classes=dataset.classes
    )
    assert info["sha256"] == meta["cache"]["classifier_sha256"]
    del classifier
    cache = MstarStandardAttackInputs(
        config["evaluation"]["standard_mstar_attack_run"],
        dataset,
        config["attacks"],
        info,
    )
    catalog = {}
    angles = {}
    scenes = {}
    refs = {}
    cases = ["clean"] + [c["algorithm"] for c in config["attacks"]]
    for i in range(0, len(dataset), 32):
        batch = range(i, min(i + 32, len(dataset)))
        x, y, ids = zip(*(dataset[j] for j in batch))
        x = torch.stack(x)
        label = torch.tensor(y)
        views = [x] + [cache.batch(c["name"], x, label, ids) for c in config["attacks"]]
        for view, x_view in zip(cases, views):
            features = descriptors(x_view)
            for j, sid in enumerate(ids):
                refs.setdefault(sid, {})[view] = {
                    name: t[j].clone() for name, t in features.items()
                }
        for sid, j in zip(ids, batch):
            r = dataset.records[j]
            angles[sid] = metadata(r, raw)
            group = (r["class"], r["target_serial"], r["depression_degrees"])
            catalog.setdefault(group, []).append(sid)
            members = scenes.setdefault(group, set())
            assert r["parent_scene"] not in members
            members.add(r["parent_scene"])
    rows = []
    for group, ids in catalog.items():
        for sid in ids:
            other_angles = [
                (distance(angles[sid], angles[other]), other)
                for other in ids
                if sid != other
            ]
            near = min((v for v in other_angles if 0.05 <= v[0] <= 5), default=None)
            far = min(
                (v for v in other_angles if 80 <= v[0] <= 100),
                key=lambda v: abs(v[0] - 90),
                default=None,
            )
            if near is None or far is None:
                continue
            for feature, ref in refs[sid]["clean"].items():
                nr = float(ref @ refs[near[1]]["clean"][feature])
                fr = float(ref @ refs[far[1]]["clean"][feature])
                for key in cases[1:]:
                    changed = float(ref @ refs[sid][key][feature])
                    rows.append(
                        dict(
                            sample=sid,
                            serial=group[1],
                            class_name=group[0],
                            near=near[1],
                            far=far[1],
                            near_angle=near[0],
                            far_angle=far[0],
                            feature=feature,
                            input=key,
                            near_sim=nr,
                            far_sim=fr,
                            attacked_sim=changed,
                        )
                    )
    with (root / "spatial" / "raw_aspect_all.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(dataset), len({r["sample"] for r in rows}), len(rows))


if __name__ == "__main__":
    main()
