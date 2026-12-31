"""Summarize matched same-ID MSTAR records, preserving repeated-measure pairing."""
from dataclasses import asdict
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as base, evaluate as ev
from advpur.research.divide_conquer import protocol as p, sampler as dc


def bootstrap(labels, repeats=10000, seed=50033):
    """Resample original IDs within each class, jointly across attacks, readers and noise."""
    rng = np.random.default_rng(seed)
    chunks = []
    for value in np.unique(labels):
        ids = np.flatnonzero(labels == value)
        chunks.append(rng.choice(ids, (repeats, len(ids)), replace=True))
    draws = np.concatenate(chunks, axis=1)
    indices = draws+len(labels)*np.arange(repeats)[:, None]
    return np.bincount(indices.ravel(), minlength=repeats*len(labels)).reshape(repeats, -1)/len(labels)


def group_name(k):
    return k.split("/")[-1].removesuffix("_8_255")


def load_record(out, meta, opts, method, seed, key):
    spec = opts["plans"][method]
    identity = dict(protocol=json_hash(meta), method=method, seed=seed, group=key,
                    plan=asdict(dc.Plan(**spec)) if spec else None)
    path = out/f"{method}_{seed}"/(key.replace("/", "__")+".pt")
    payload = ev.cross.cached(path, identity)
    y = payload["output"]
    if y.shape != (len(meta["labels"]), 1, 128, 128) or not y.isfinite().all() or y.min() < 0 or y.max() > 1:
        raise ValueError(path)
    return payload


def collect(split, methods, seeds):
    opts = p.settings("mstar_linear")
    out = resolve_path(opts["output"])/split
    meta = base.read_json(out/"protocol.json")
    labels = np.array(meta["labels"])
    if split == "test" and (len(labels) != 200 or json_hash(meta["ids"]) != ev.SAMPLE_ID):
        raise ValueError("Wrong fixed evaluation table")
    if len(set(meta["ids"])) != len(labels) or meta["prior"] != "shared" or meta["mask_reader"] != "resnet18":
        raise ValueError("Sample IDs or model changed")
    groups = list(meta["inputs"])
    assert groups[0] == "clean"
    pairs, by_id = {}, []
    masks = {}
    for seed in seeds:
        for key in groups:
            for method in methods:
                rec = load_record(out, meta, opts, method, seed, key)
                scores = {k: v.numpy() for k,v in rec["scores"].items()}
                if method == "raw" and p.digest([rec["output"]]) != meta["inputs"][key]:
                    raise ValueError("Input images changed")
                if rec["mask"] is not None:
                    mask = rec["mask"].bool()
                    mkey = method, key
                    if mkey not in masks:
                        masks[mkey] = mask
                    if not torch.equal(masks[mkey], mask):
                        raise ValueError("Masks changed between repeated observations")
                correct = np.stack([scores[k] == labels for k in ev.READERS])
                pairs[method, seed, key] = dict(accuracy=correct[0].astype(float), others=correct[1:].mean(0),
                    all_readers=correct.all(0).astype(float), **{k: scores[k] for k in ev.READERS},
                    **{k: scores[k] for k in ("ssim","rmse","bright_iou","edge_cos","change",
                                              "area","mask_iou","perturbation_share") if k in scores})
                for j, label in enumerate(labels):
                    by_id.append(dict(variant=method, group=group_name(key), seed=seed, index=j, label=label,
                        predictions="|".join(str(int(scores[k][j])) for k in ev.READERS),
                        rmse=round(float(scores["rmse"][j]), 5), ssim=round(float(scores["ssim"][j]), 7),
                        edge=round(float(scores["edge_cos"][j]), 6), bright=round(float(scores["bright_iou"][j]), 6)))
    for original, shifted in (("dc200", "shift200"), ("top15","shift15")):
        if shifted in methods:
            for k in groups:
                a = masks[original, k]
                assert torch.equal(a.roll((64,64),(-2,-1)), masks[shifted, k])
    # Archive indices refer to the original sample IDs, never to independent draws.
    dst = p.DOC/"results"/("mstar_"+split)
    dst.mkdir(exist_ok=True, parents=True)
    atomic_json(dst/"protocol.json", dict(record=meta, protocol_sha256=json_hash(meta),
                plans={k: opts["plans"][k] for k in methods}, seeds=seeds, prediction_order=list(ev.READERS),
                sampler_protocol=p.code_hashes(p.__file__), bootstrap=dict(n=10000, seed=50033, strata="class")))
    base.save_csv(dst/"per_image.csv", by_id)
    return dst, labels, pairs, groups


def summarize(dst, labels, pairs, methods, groups, seeds):
    stats, paired, grouped = [], [], {}
    for method in methods:
        for title, members in [(group_name(k), [k]) for k in groups]+[("attack_mean",groups[1:])]:
            records = [pairs[method,seed,k] for seed in seeds for k in members]
            raw = [pairs["raw",seed,k] for seed in seeds for k in members]
            data = {k: np.stack([z[k] for z in records]) for k in records[0]}
            grouped[method,title] = data
            baseline = np.stack([z["accuracy"] for z in raw])
            accuracy = data["accuracy"]
            row = dict(variant=method, group=title, n_ids=len(labels), draws=len(records),
                       accuracy=accuracy.mean(), correct=int(accuracy.sum()),
                       fixed=int(((baseline==0) & (accuracy==1)).sum()),
                       broken=int(((baseline==1) & (accuracy==0)).sum()),
                       by_seed="|".join(str(int(np.array([pairs[method,s,k]["accuracy"] for k in members]).sum()))
                                        for s in seeds))
            for key in ev.READERS[1:]:
                row[key] = (data[key] == labels).mean()
            for k in ("others","all_readers","ssim","rmse","bright_iou","edge_cos","change",
                      "area","mask_iou","perturbation_share"):
                row[k] = data[k].mean() if k in data and not (
                    k in {"mask_iou", "perturbation_share"} and (title=="clean" or method=="empty200")) else ""
            stats.append(row)
    weights = bootstrap(labels)
    comparisons = [("dc200", k) for k in methods if k not in ("dc200","raw")]
    comparisons.extend(("top15", k) for k in ("shift15","u120","u200") if "top15" in methods and k in methods)
    for primary, compare in comparisons:
        for title in [group_name(k) for k in groups]+["attack_mean"]:
            a, b = grouped[primary,title], grouped[compare,title]
            row = dict(left=primary, right=compare, group=title, n_ids=len(labels),
                       wins=int((a["accuracy"]>b["accuracy"]).sum()), losses=int((a["accuracy"]<b["accuracy"]).sum()))
            keys = ["accuracy","others","ssim","rmse","bright_iou","edge_cos"]
            delta = np.stack([(a[k].astype(float)-b[k]).mean(0) for k in keys], axis=1)
            bounds = np.quantile(weights@delta, [.025, .975], axis=0)
            for j,k in enumerate(keys):
                row.update({k:delta[:, j].mean(), k+"_lo":bounds[0,j], k+"_hi":bounds[1,j]})
            paired.append(row)
    for name, rows in [("summary",stats),("paired",paired)]:
        base.save_csv(dst/(name+".csv"), [{k: round(float(v), 8) if isinstance(v, (np.floating, float)) else v
                                         for k,v in r.items()} for r in rows])
    for item in stats:
        if item["group"] in ("clean","attack_mean"):
            print(item["variant"], item["group"], *(round(float(item[k]),4) for k in
                  ("accuracy","ssim","rmse","others","bright_iou")), item["by_seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["pilot","test"], required=True)
    parser.add_argument("--plans", nargs="+", required=True)
    args = parser.parse_args()
    opts = p.settings("mstar_linear")
    seeds = [opts["pilot_seed"]] if args.split=="pilot" else opts["test_seeds"]
    if not {"dc200","raw"}.issubset(args.plans):
        parser.error("Include dc200 and raw")
    dst, labels, pairs, groups = collect(args.split, args.plans, seeds)
    summarize(dst, labels, pairs, args.plans, groups, seeds)
