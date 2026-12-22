"""Paired inference and CSV provenance for output-only restoration studies."""

import csv
import time

import torch
from adaptive_compare import measures
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_screen import validation
from spatial_anchor import locked, manifest_path, reload_images
from spatial_fit import load_evidence
from study import record

from advpur.common.artifacts import file_hash


def inputs_and_context(cfg, stage):
    s, base, path, seeds, source, orig, lock = locked(cfg, stage)
    if stage == "primary":
        clf, views, y, ids, meta = inputs(cfg, stage)
        old = None
    else:
        classifiers, views, y, ids, meta = validation(cfg)
        clf, old = classifiers["target"], classifiers["source"]
        views["half"] = torch.lerp(views["clean"], views["pgd10"], 0.5)
    if (
        list(ids) != orig["ids"]
        or list(views) != orig["views"]
        or lock["classifier"] != meta["classifier"]
    ):
        raise ValueError("Changed deployment inputs")
    heat, heat_hash = references(cfg, meta["split"], ids)
    if heat_hash != orig["labels_sha256"]:
        raise ValueError("Changed reference")
    net, digest = load_evidence(cfg)
    meta.update(
        stage=stage,
        seeds=seeds,
        ids=list(ids),
        views=list(views),
        anchor=s["anchor"],
        lock=lock,
        net=digest,
        reference_sha256=heat_hash,
        source_classifier=meta.get("source"),
        batch=orig["batch"],
        anchors={str(k): file_hash(manifest_path(path, k)) for k in seeds},
        source_protocol=file_hash(source / "protocol.json"),
    )
    return base, meta, clf, old, views, y, heat, net


def write_predictions(cfg, sub, meta, clf, old, views, y, heat, net, operator):
    ids = meta["ids"]
    stage = meta["stage"]
    protocol = sub / "protocol.json"
    if protocol.exists():
        existing = read(protocol)
        # Old protection runs recorded batch and source via the anchor manifests.
        for key in ("batch", "source_protocol"):
            existing.setdefault(key, meta[key])
        if existing != meta:
            raise ValueError("Different run at output directory")
    else:
        record(protocol, meta)
    if (sub / "pred.csv").exists():
        return
    partial = sub / "pred.pending"
    batch = meta["batch"]
    start = time.monotonic()
    with partial.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "seed",
                "sample",
                "view",
                "method",
                "label",
                "pred",
                "old_pred",
                "rms",
                "weight",
                "mse",
                "edit",
                "asc_cos",
                "asc_mse",
            ]
            + [f"logit_{i}" for i in range(10)]
        )
        for seed in meta["seeds"]:
            images, info = reload_images(cfg, stage, seed, ids)
            if (
                info["lock"] != meta["lock"]
                or info["source_protocol"] != meta["source_protocol"]
            ):
                raise ValueError("Unexpected anchor source")
            for i in range(0, len(ids), batch):
                sl = slice(i, i + batch)
                ref = views["clean"][sl].cuda()
                h = heat[sl].cuda()
                label = y[sl].cuda()
                for view, xs in views.items():
                    x = xs[sl].cuda()
                    z = images[view][sl].cuda()
                    corrections = operator(x, z, net(x))
                    stats = []
                    for rule in meta["methods"].values():
                        v, w = (
                            corrections.apply(**rule)
                            if rule
                            else (z, torch.zeros_like(z))
                        )
                        logits = clf(v)
                        pred = logits.argmax(1)
                        legacy = (
                            old(v).argmax(1)
                            if old is not None
                            else torch.full_like(label, -1)
                        )
                        a = measures(v, x, ref, h, w, w.mean((1, 2, 3)))
                        vals = torch.stack(
                            [
                                label,
                                pred,
                                legacy,
                                255 * (v - z).square().mean((1, 2, 3)).sqrt(),
                                w.mean((1, 2, 3)),
                                a["mse"],
                                a["edit"],
                                a["asc_cos"],
                                a["asc_mse"],
                            ],
                            1,
                        )
                        stats.append(torch.cat([vals, logits], 1))
                    for method, rows in zip(
                        meta["methods"], torch.stack(stats).tolist(), strict=True
                    ):
                        for sid, row in zip(ids[sl], rows, strict=True):
                            writer.writerow(
                                [seed, sid, view, method, *map(int, row[:3]), *row[3:]]
                            )
                f.flush()
                print(
                    stage,
                    seed,
                    min(i + batch, len(ids)),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    partial.replace(sub / "pred.csv")
