"""Independent, cache-free audit from the compact per-image CSVs. No torch or GPU required."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[3] / "docs/research/aaopt_puriflow"
ROUTES = ("clean", "pgd", "fgsm", "aa")
SELECT = dict(clean=[0], pgd=[1], fgsm=[2], aa=[3], attacks=[1, 2, 3])


def read(folder, name):
    return json.loads((folder/(name+".json")).read_text(encoding="utf-8"))


def table(folder, name):
    with (folder/(name+".csv")).open(encoding="utf-8", newline="") as s:
        return list(csv.DictReader(s))


def close(a, b):
    if not np.isclose(float(a), float(b), rtol=2e-7, atol=1e-7):
        raise ValueError((a, b))


def check(dataset):
    folder = DOC / dataset
    meta, cohort = read(folder, "methods"), read(folder, "cohort")
    file = folder / "images.csv.gz"
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta["data_sha256"]:
        raise ValueError("Image table changed")
    labels, ids = np.asarray(cohort["labels"]), cohort["ids"]
    if len(set(ids)) != 200 or list(labels) != list(range(10))*20:
        raise ValueError("Unbalanced cohort")
    methods = sum(meta["grid"]["groups"].values(), [])
    decisions = {m: np.full((4, 200), -1) for m in methods}
    quality = {}
    with gzip.open(file, "rt", encoding="utf-8", newline="") as s:
        for row in csv.DictReader(s):
            m, j, i = row["method"], ROUTES.index(row["route"]), int(row["index"])
            if decisions[m][j, i] != -1 or row["id"] != ids[i] or int(row["label"]) != labels[i]:
                raise ValueError("Wrong pairing, label or duplicate")
            decisions[m][j, i] = int(row["pred"])
            quality.setdefault((m, j), []).append(row)
    if any(v.min() < 0 or v.max() >= 10 for v in decisions.values()):
        raise ValueError("Invalid prediction")
    for j, k in enumerate(("clean", "pgd_8_255", "fgsm_8_255", "autoattack_8_255")):
        if list(decisions["input"][j]) != cohort["inputs"][k]["predictions"]:
            raise ValueError("Different input")
    hits = {m: v == labels for m, v in decisions.items()}
    original = hits["input"][0]
    rows = table(folder, "summary")
    if {(r["method"], r["route"]) for r in rows} != {(m, k) for m in methods for k in SELECT}:
        raise ValueError("Incomplete summary")
    for row in rows:
        m, use = row["method"], SELECT[row["route"]]
        h = hits[m][use]
        close(row["n"], h.size)
        close(row["correct"], h.sum())
        close(row["accuracy"], h.mean()*100)
        close(row["lost_from_clean"], (original & ~h).sum())
        close(row["rescued"], (~original & h).sum())
        eligible = original & ~hits["input"][use]
        close(row["eligible"], eligible.sum())
        close(row["recovered"], (eligible & h).sum())
        if len(use) == 3:
            close(row["all_three_correct"], h.all(0).sum())
        for field in ("ssim", "rmse", "moved", "edge_cos", "ce", "layer1_rel", "layer4_rel"):
            close(row[field], np.mean([float(r[field]) for j in use for r in quality[m, j]]))
    config = meta["grid"]["bootstrap"]
    rng = np.random.default_rng(config["seed"])
    blocks = [rng.multinomial(20, [.05]*20, size=config["draws"]) for _ in range(10)]
    counts = np.stack(blocks, 2).reshape(config["draws"], 200)
    paired = table(folder, "paired")
    for row in paired:
        use = SELECT[row["route"]]
        diff = hits[row["method"]][use].astype(int) - hits[row["reference"]][use]
        close(row["gain"], (diff > 0).sum())
        close(row["loss"], (diff < 0).sum())
        close(row["delta_pp"], diff.mean()*100)
        means = (counts @ diff.sum(0)) / (2*len(use))
        low, high = np.percentile(means, [2.5, 97.5])
        close(row["low"], low)
        close(row["high"], high)
    model = read(folder, "training")
    if (model["identity"]["classifier"] != cohort["sha256"] or model["identity"]["smoke"]
            or not model["stopped"] or model["best_sha"] != meta["weights"]["aaopt"]["perturbation"]["sha256"]
            or model["selected"] != min(model["history"], key=lambda h: h["val"]["uniform"]["eps_mse"])["step"]
            or set(model["pairs"]["splits"]) != {"train", "val"}):
        raise ValueError("Unbound model or validation selection")
    print(dataset, len(methods)*800, "images", len(rows), "summary rows", len(paired), "paired CIs OK")


if __name__ == "__main__":
    for key in ("cifar10", "mstar"):
        check(key)
