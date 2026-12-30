"""CPU recount. Summaries use the original 200 IDs, never 400 pseudo-replicates."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear.cross_attack import engine, protocol
from advpur.research.diffpure.mstar_linear.layer_recovery import capture as c, metrics as m
from advpur.research.diffpure.mstar_linear.spatial import audit

TABLES = c.ROOT/"results"
LOCAL = resolve_path(c.resources.configuration()["linear_retraining"]["output"])/"layer_recovery_v1"
PRIMARY = ("x_a", "x_dx", "x_da", "dx_da", "x_da2", "dx_da2", "dx_dx2", "other_da",
           "x_da_centered", "dist_x_a", "dist_x_dx", "dist_x_da", "dist_dx_da",
           "dist_x_da2", "interaction", "same_raw", "diff_raw", "own_raw", "own_centered")
INTERVALS = ("delta", "delta2", "near_gain", "near_gain2", "match_gain", "match_gain_centered",
             "same_noise_gain", "high_gain", "low_gain", "hot_gain", "full_gain", "centered_gain")


def mean(x):
    return float(x.double().mean())


def encode(values):
    if values.shape != (200,) or not (0 <= values.min() <= values.max() <= 9):
        raise ValueError("Unexpected predictions")
    return "".join(map(str, values.tolist()))


def write(name, rows):
    path = TABLES/(name+".csv")
    c.protocol.save_csv(path, rows)
    return file_hash(path)


def summarize():
    completion = c.read_json(LOCAL/"completed.json")
    identity = completion["identity"]
    if any(file_hash(ROOT/path) != digest for path, digest in identity["code"].items()):
        raise ValueError("Check observation source before recounting")
    def load(tag):
        return protocol.cached(LOCAL/(tag+".pt"), identity)
    raw = load("raw")
    with (c.OLD/"linear.csv").open(encoding="utf-8", newline="") as f:
        previous = {(r["stage"], int(r["layer"])): float(r["centered_cosine"]) for r in csv.DictReader(f)}
    y = torch.arange(200) % 10
    draws = audit.indices(len(y))
    tables = {k: [] for k in ("features", "distribution", "regions", "intervals", "decisions",
                               "chips", "trajectory", "contrast")}
    replay, predictions, store = {}, {}, {}
    original = {}
    for tag in ("raw", *c.STAGES):
        record = load(tag)
        present = record["pred" if tag == "raw" else "original"]
        original[tag] = {k: encode(v) for k, v in present.items()}
        x, a = (present[k] == y for k in ("x", "a"))
        tables["trajectory"].append(dict(stage=tag, n=len(y), clean=int(x.sum()), attacked=int(a.sum()),
                                        lost=int((x & ~a).sum()), gained=int((~x & a).sum()),
                                        independent=int((present["a2"] == y).sum()) if tag != "raw" else "",
                                        **{k: mean(v) for k, v in record["image"].items()}))
        if tag == "raw":
            continue
        if record["stage"] != tag:
            raise ValueError("Unexpected stage")
        replay[tag] = record["replay"]
        for layer in range(1, 5):
            reg = record["regions"][layer]
            reg["hot_gain"] = reg["hot_da"]-reg["hot_raw"]
            tables["regions"].append(dict(stage=tag, layer=layer, n=len(y), **{k: mean(v) for k, v in reg.items()}))
            for view in m.VIEWS:
                key = dict(stage=tag, layer=layer, view=view, n=len(y))
                vectors = record["values"][layer, view]
                gap = previous.get((tag, layer))
                if view == "gap" and gap is not None:
                    if abs(mean(vectors["dx_da"])-gap) > 1.e-7 or abs(mean(vectors["x_a"])-previous["raw", layer]) > 1.e-7:
                        raise ValueError("Earlier centered cosine changed")
                decisions = {k: v for k, v in vectors.items() if k.startswith("knn_")}
                predictions[f"{tag}/{layer}/{view}"] = {k: encode(v) for k, v in decisions.items()}
                tables["decisions"].append(dict(**key, **{k: int((v == y).sum()) for k, v in decisions.items()}))
                measures = {k: v for k, v in vectors.items() if k not in decisions}
                measures["centered_gain"] = measures["x_da_centered"]-measures["x_a"]
                for k in ("dist_x_da", "dist_x_dx", "dist_dx_da"):
                    measures[k+"_sq"] = measures[k].square()
                tables["features"].append(dict(**key, **{k: mean(v) for k, v in measures.items()}))
                for role, row in record["distribution"][layer, view].items():
                    tables["distribution"].append(dict(**key, role=role, **row))
                if view == "map":
                    measures.update(reg)
                    store[tag, layer] = measures
                    for i in range(len(y)):
                        tables["chips"].append(dict(stage=tag, layer=layer, index=i,
                                                    **{k: round(float(measures[k][i]), 8) for k in PRIMARY}))
                for metric in INTERVALS:
                    if metric in measures:
                        tables["intervals"].append(dict(**key, metric=metric,
                                                        **audit.interval(measures[metric].numpy(), draws)))
        print("recounted", tag, flush=True)
    for start, end in (("first", "train_zero"), ("first", "q140"), ("ddim01", "ddim20"),
                       ("direct01", "direct20"), ("ddim20", "direct20"), ("train_zero", "direct20")):
        for layer in range(1, 5):
            for metric in ("x_da", "dist_x_da", "dx_da", "dx_da2", "x_da_centered", "high_da", "low_da",
                           "hot_da", "own_raw", "own_centered", "both"):
                a, b = (store[t, layer][metric].double() for t in (start, end))
                tables["contrast"].append(dict(before=start, after=end, layer=layer, metric=metric,
                                               **audit.interval((b-a).numpy(), draws)))
    TABLES.mkdir(exist_ok=True, parents=True)
    hashes = {k: write(k, v) for k, v in tables.items()}
    out = TABLES/"predictions.json"
    atomic_json(out, dict(original=original, nearest=predictions))
    from advpur.common.artifacts import json_hash
    atomic_json(TABLES/"protocol.json", dict(**completion, replay=replay, tables=hashes,
                predictions=json_hash(c.read_json(out)), bootstrap=dict(seed=audit.BOOTSTRAP_SEED, draws=audit.SAMPLES),
                recount=engine.code(__file__, audit.__file__)))
    print({k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    torch.set_num_threads(3)
    summarize()
