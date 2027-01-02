"""Recheck clean validation paths and the separate five-step MSTAR step-size contrast."""
from __future__ import annotations

import csv
import gzip

import numpy as np

from scripts.research.aaopt_puriflow.check_tables import DOC, ROUTES, SELECT, close, read, table


def groups(folder, name, cohort):
    labels = dict(zip(cohort["ids"], cohort["labels"], strict=True))
    out = {}
    with gzip.open(folder / (name+".csv.gz"), "rt", encoding="utf-8", newline="") as s:
        for r in csv.DictReader(s):
            key = (r["sr"], r["condition"]) if "sr" in r else (r["method"], r["route"])
            batch = out.setdefault(key, {})
            if (r["id"] in batch or int(r["label"]) != labels[r["id"]]
                    or int(r["pred"]) not in range(10)):
                raise ValueError(f"{name} pairing error")
            batch[r["id"]] = r
    if not all(list(batch) == cohort["ids"] for batch in out.values()):
        raise ValueError("Incomplete or reordered group")
    return out


def path_check(folder):
    val = read(folder, "validation_path")
    orig = read(folder, "validation_iosd")
    if (any(val[k] != v for k,v in orig.items()) or not val["post_hoc"]
            or val["labels"] != list(range(10))*10 or any(not k.startswith("val/") for k in val["ids"])):
        raise ValueError("Mixed validation sets")
    obs = groups(folder, "validation_path_images", val)
    seen = set()
    for r in table(folder, "validation_path") + table(folder, "validation_detail"):
        key = (r["sr"], "step_"+r["step"] if "step" in r else r["condition"])
        seen.add(key)
        batch = obs[key]
        predictions = np.asarray([int(v["pred"]) for v in batch.values()])
        close(r["n"], len(batch))
        close(r["correct"], (predictions == val["labels"]).sum())
        for i in range(10):
            close(r[f"class_{i}"], (predictions == i).sum())
        for k in ("ssim", "detail_rms", "detail_cos", "rmse", "mean_rmse", "bright_iou",
                  "edge_cos", "layer1_rel", "layer4_rel", "clip_fraction"):
            close(r[k], np.mean([float(v[k]) for v in batch.values()]))
        if key[1]=="final":
            for uid, item in batch.items():
                ref = obs[key[0], "step_20"][uid]
                if any(v != ref[k] for k, v in item.items() if k != "condition"):
                    raise ValueError("Unpaired final image")
    if seen != set(obs) or len(seen)!=54:
        raise ValueError("Partial validation trace")
    # At the smaller step size and same noise range, the two runs share their prefix.
    short = table(folder, "validation_iosd")
    for r in table(folder, "validation_path"):
        if int(r["step"]) > 5:
            continue
        ref, = (b for b in short if b["sr"] == r["sr"] and b["step"] == r["step"]
                and float(b["lr"]) == .01 and float(b["sigma_low"]) == .15)
        for k in ("correct","rmse","bright_iou"):
            close(r[k], ref[k])
        if abs(float(r["ssim"])-float(ref["ssim64"])) > 2e-6:
            raise ValueError("Different SSIM on shared trajectory prefix")
    print("MSTAR validation: 54 x 100 readouts, first five updates and final images verified")


def step_check(folder):
    cohort = read(folder, "cohort")
    controls = groups(folder, "step_images", cohort)
    basic = groups(folder, "images", cohort)
    if set(controls).intersection(basic) or len(controls)!=8:
        raise ValueError("Control grid changed")
    observations = {**controls, **basic}
    def values(m, route, key):
        return np.array([[float(r[key]) for r in observations[m, ROUTES[j]].values()]
                         for j in SELECT[route]])
    def hits(m, route):
        return values(m, route, "pred") == cohort["labels"]
    for row in table(folder, "step_control"):
        name, route = row["method"], row["route"]
        h = hits(name, route)
        close(row["n"], h.size)
        close(row["accuracy"], h.mean()*100)
        close(row["lost_from_clean"], (hits("input", "clean") & ~h).sum())
        for k in ("rmse", "ssim", "edge_cos", "layer1_rel", "layer4_rel", "bright_iou"):
            close(row[k], values(name, route, k).mean())
    cfg = read(folder, "methods")["grid"]["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    blocks = [rng.multinomial(20, [.05]*20, size=cfg["draws"]) for _ in range(10)]
    counts = np.stack(blocks, 2).reshape(cfg["draws"], 200)
    for row in table(folder, "step_paired"):
        a = hits(row["method"], row["route"])
        b = hits(row["reference"], row["route"])
        diff = a.astype(int)-b
        means = counts @ diff.sum(0)/(2*len(diff))
        close(row["gain"], (diff>0).sum())
        close(row["loss"], (diff<0).sum())
        close(row["delta_pp"], diff.mean()*100)
        close(row["low"], np.percentile(means, 2.5))
        close(row["high"], np.percentile(means, 97.5))
    print("MSTAR test: 2 x 800 control images, metrics and paired intervals verified")


if __name__ == "__main__":
    path_check(DOC / "mstar")
    step_check(DOC / "mstar")
