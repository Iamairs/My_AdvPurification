"""Audit exported rows using the local FP32 images. All image metrics run in FP64 on CPU."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

import torch

from advpur.common.artifacts import atomic_json
from advpur.common.models.classifier import load_classifier
from advpur.research.mimicdiffusion import experiment as exp, resources as r


def batch(dataset, methods, name, route):
    path = exp.cache_path(dataset, name, route)
    if exp.file_hash(path) != methods[name]["files"][route]:
        raise ValueError(f"Changed cache at {path}")
    data = torch.load(path, weights_only=True, map_location="cpu")
    x = data["image"]
    if x.dtype != torch.float32 or len(x) != 200 or x.min() < 0 or x.max() > 1 or not x.isfinite().all():
        raise ValueError("Invalid input to classification")
    return x


@torch.no_grad()
def run(ds):
    folder = r.DOC / ds
    cohort, methods = (r.sar.read_json(folder / (name+".json")) for name in ("cohort", "methods"))
    with (folder/"samples.csv").open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    cfg = r.configuration(ds)["classifier"]
    reader, info = load_classifier(cfg["checkpoint"], torch.device("cpu"), cohort["classes"], settings=cfg)
    if info["sha256"] != cohort["sha256"] or reader.training:
        raise ValueError("Wrong classification weights")
    sources = {route:batch(ds, methods, "input", route) for route in r.ROUTES}
    for route, x in sources.items():
        if r.digest([x]) != cohort["inputs"][route]["sha256"]:
            raise ValueError("Input digest changed")
    clean = sources["clean"]
    metrics = exp.measures if ds == "mstar" else exp.rgb_metrics
    n, max_diff, changes = 0, {}, []
    for name in methods:
        clean_out = batch(ds, methods, name, "clean")
        for route in r.ROUTES:
            x = clean_out if route == "clean" else batch(ds, methods, name, route)
            group = [row for row in rows if row["method"] == name and row["route"] == route]
            if [row["id"] for row in group] != cohort["ids"] or list(x.shape) != cohort["shape"]:
                raise ValueError("Mismatch in test order or shape")
            for offset in range(0, len(x), 16):
                sl = slice(offset, offset+16)
                logits = reader(x[sl])
                if not logits.isfinite().all():
                    raise ValueError("Nonfinite prediction")
                scores = logits.argmax(1)
                for ix, row in enumerate(group[sl]):
                    score = int(scores[ix])
                    original = int(row["pred"])
                    if original != score:
                        changes.append(dict(method=name, route=route, id=row["id"], label=int(row["label"]),
                                            gpu=original, cpu=score, cpu_gap=float(logits[ix,score]-logits[ix,original])))
                a = x[sl].double()
                values = metrics(a, clean[sl].double())
                for k, other in (("moved", sources[route]), ("paired_rmse", clean_out)):
                    values[k] = (a-other[sl].double()).square().flatten(1).mean(1).sqrt()*255
                for k, actual in values.items():
                    expected = torch.tensor([float(row[k]) for row in group[sl]], dtype=torch.float64)
                    if not torch.isfinite(actual).all():
                        raise ValueError("Nonfinite CPU image measure")
                    gap = float((actual-expected).abs().max())
                    max_diff[k] = max(gap, max_diff.get(k, 0.))
                n += len(scores)
        print(ds, name, n, "CPU/GPU class differences", len(changes), flush=True)
    if n != len(rows):
        raise ValueError("Incomplete audit")
    audit = dict(dataset=ds, n=n, reader=cohort["sha256"], images="cached FP32 after clipping",
                 measures="CPU FP64", max_absolute_difference=max_diff, classification="CPU FP32",
                 class_differences=changes, records=exp.json_hash(rows))
    print("max difference", max_diff, "prediction differences", changes[:3], flush=True)
    atomic_json(folder / "image_audit.json", audit)


if __name__ == "__main__":
    torch.set_num_threads(3)
    for dataset in r.DATASETS:
        run(dataset)
