"""Recount the small first-prediction study and fit descriptive linear probes on CPU."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear import cross_read as cr, first_geometry as fg, first_local
from advpur.research.diffpure.mstar_linear import inference, resources
from advpur.research.diffpure.mstar_linear.resources import read_json

FOLDER = "first_geometry_v1"
DOC = inference.RECORDS/"first_geometry"
TAGS = (*fg.EARLY, *fg.TRAJECTORY)


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def layers(descriptors, route, tag):
    return descriptors[route]["feat_"+tag].double().split((64, 128, 256, 512), dim=1)


def classify(data):
    labels, training, pack = data["test"], data["train"], data["descriptors"]
    rows, probes, predictions = [], {}, {}
    for tag in TAGS:
        for layer, (train, a, b) in enumerate(zip(*(layers(pack, k, tag) for k in ("train", "clean", cr.RESNET)),
                                                   strict=True), 1):
            probe = fg.fit(train, training)
            normal, attacked = (fg.scores(probe, value) for value in (a, b))
            ok, ratio = fg.pressure(normal, attacked, labels)
            delta = b-a
            centers = torch.stack([train[training == i].mean(0) for i in range(10)])
            separation = torch.pdist(centers).mean()
            shift = delta.norm(dim=1).mean()
            center = train.mean(0)
            row = dict(stage=tag, layer=layer, width=train.shape[1], n=len(labels),
                       clean=fg.count(normal, labels), pgd=fg.count(attacked, labels),
                       positive_margin=int(ok.sum()), crossed=int((ratio >= 1).sum()),
                       median_fraction=float(torch.quantile(ratio, .5)),
                       same=int((normal.argmax(1) == attacked.argmax(1)).sum()),
                       mean_change=float(shift), class_separation=float(separation), relative_shift=float(shift/separation),
                       centered_cosine=float(F.cosine_similarity(a-center, b-center).mean()),
                       pgd_fit_clean="", pgd_fit_pgd="", original_clean="", original_pgd="")
            if tag in fg.EARLY:
                # Separate diagnostic only. This model has seen the training PGD-10 labels.
                alternative = fg.fit(layers(pack, "train_pgd", tag)[layer-1], training)
                row["pgd_fit_clean"] = fg.count(fg.scores(alternative, a), labels)
                row["pgd_fit_pgd"] = fg.count(fg.scores(alternative, b), labels)
            if layer == 4:
                row["original_clean"], row["original_pgd"] = (
                    int((pack[k]["fc_"+tag] == labels).sum()) for k in ("clean", cr.RESNET))
                probes[tag] = probe
                predictions[tag] = dict(clean=normal.argmax(1), pgd=attacked.argmax(1))
            rows.append(row)
    return rows, probes, predictions


def intervene(data, probes):
    pack, labels = data["descriptors"], data["test"]
    results = []
    for a, b in (("weak", "first"), ("ddim01", "ddim20")):
        base = {k: layers(pack, "clean", k)[-1] for k in (a, b)}
        diff = {k: layers(pack, cr.RESNET, k)[-1]-base[k] for k in (a, b)}
        adjusted = dict(zip((a, b), fg.equal_length(diff[a], diff[b]), strict=True))
        for reference in (a, b):
            for space in ("image", "feature"):
                ok, lengths = {}, {}
                for key in (a, b):
                    if space == "image":
                        saved = data["pixel"]["swaps"][reference][key]
                        query = saved["feature"]
                        lengths[key] = float(saved["rms"].mean())
                    else:
                        query = base[reference]+adjusted[key]
                        lengths[key] = float(adjusted[key].norm(dim=1).mean())
                    decision = fg.scores(probes[reference], query)
                    ok[key] = decision.argmax(1) == labels
                results.append(dict(space=space, base=reference, n=len(labels), left=a, right=b,
                                    left_length=lengths[a], right_length=lengths[b],
                                    left_correct=int(ok[a].sum()), right_correct=int(ok[b].sum()),
                                    left_only=int((ok[a] & ~ok[b]).sum()), right_only=int((ok[b] & ~ok[a]).sum())))
    return results


def local_rows(data, previous):
    labels = data["test"]
    rows = []
    for source, versions in data["local"]["results"].items():
        raw = versions["input"]
        for name, row in versions.items():
            total = dict(source=source, method=name, n=len(labels))
            if any(v.shape != labels.shape or not v.isfinite().all() for v in row.values()):
                raise ValueError("Invalid local image metrics")
            for key in cr.GUIDES:
                original = previous["decisions"]["input"][source]["input"][key]
                if "".join(map(str, raw[key].tolist())) != original:
                    raise ValueError("Unmatched input decisions")
                total[key] = int((row[key] == labels).sum())
            improved = []
            for key in ("rmse", "ssim", "bright_iou", "edge_cos", "change"):
                total[key] = float(row[key].double().mean())
                if key != "change":
                    improved.append(row[key] < raw[key] if key == "rmse" else row[key] > raw[key])
            total["all_improved"] = int(torch.stack(improved).all(0).sum())
            total["lower_rmse_than_raw_filter"] = int((row["rmse"] < versions["raw_local"]["rmse"]).sum())
            if source != "clean":
                before = raw[source] == labels
                after = row[source] == labels
                total["joint_recovery"] = int((~before & after & torch.stack(improved).all(0)).sum())
            else:
                total["joint_recovery"] = ""
            rows.append(total)
    return rows


def run():
    cfg = resources.configuration()
    path = resolve_path(cfg["linear_retraining"]["output"])/FOLDER/"probe.pt"
    record = read_json(path.with_suffix(".json"))
    if record["sha256"] != file_hash(path):
        raise ValueError("Unexpected feature file")
    data = torch.load(path, map_location="cpu", weights_only=True)
    protocol = data["protocol"]
    previous = read_json(inference.RECORDS/"vgg_vit200.json")
    code = (Path(__file__).with_name("probe_first.py"), fg.__file__, fg.tr.__file__, first_local.__file__)
    if (protocol != record["protocol"] or protocol["code"] != {Path(p).name: file_hash(p) for p in code}
            or protocol["test_ids"] != previous["protocol"]["dataset"]["sample_ids_sha256"]
            or protocol["test_field"] != previous["protocol"]["field"]
            or protocol["weights"] != read_json(inference.RECORDS/"training.json")["stages"]["shared"]["sha256"]
            or not torch.equal(data["test"], torch.arange(10).repeat(20))
            or not torch.equal(data["train"].bincount(), torch.full((10,), fg.PER_CLASS))):
        raise ValueError("Wrong data, weights, scripts or split")
    rows, probes, predictions = classify(data)
    metrics = []
    for t, item in data["pixel"]["metrics"].items():
        # FP32 normalization may exceed unity by a few ulps. The raw pair is exactly parallel.
        means = {k: float(v.double().mean()) for k, v in item.items()}
        if t == "raw":
            torch.testing.assert_close(item["cosine"], torch.ones_like(item["cosine"]), rtol=0, atol=1e-4)
            means["cosine"] = 1.
        metrics.append(dict(stage=t, n=len(data["test"]), **means))
    tables = dict(linear=rows, pixel=metrics, swap=intervene(data, probes), local=local_rows(data, previous))
    DOC.mkdir(exist_ok=True)
    for key, values in tables.items():
        save(DOC/(key+".csv"), values)
        print(key, *[r for r in values if r.get("layer", 4) == 4], sep="\n")
    decisions = {k: {r: "".join(map(str, v.tolist())) for r, v in item.items()} for k, item in predictions.items()}
    fc = {tag: {key: "".join(map(str, data["descriptors"][k]["fc_"+tag].tolist()))
                for key, k in [("clean", "clean"), ("pgd", cr.RESNET)]} for tag in TAGS}
    atomic_json(DOC/"protocol.json", dict(**record, procedure=file_hash(__file__), decisions=decisions, original_head=fc,
                tables={key: file_hash(DOC/(key+".csv")) for key in tables}))


if __name__ == "__main__":
    torch.set_num_threads(3)
    run()
