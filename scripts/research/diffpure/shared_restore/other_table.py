"""Summarize smaller amplitude and held-out serial number results without changing the estimator."""
import argparse
import hashlib
import json
import numpy as np

import cross_reader as cross
import tables


METRICS = ("ssim", "rmse", "edge_cos", "bright_iou", "displacement", *cross.EXTRA)


def load(dest):
    meta = json.loads((dest/"complete.json").read_text(encoding="utf-8-sig"))
    blocks, ids = {}, None
    for route, checksum in meta["hashes"].items():
        path = dest/(route+".csv")
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError("Scored output changed")
        queries, group = tables.collect(path, cross.NAMES, n=meta["n"], metrics=METRICS)
        if ids is None:
            ids = queries
        if ids != queries or not all(k[0] == route for k in group):
            raise ValueError("Image pairing failure")
        blocks.update(group)
    return ids, blocks


def summarize(dest):
    ids, values = load(dest)
    y = np.array([label for sid, label in ids])
    weights = tables.paired_weights(y)
    methods = sorted({m for rt, m in values})
    if dest.name == "vehicle":
        if len(y) != 3569 or set(y) != {1, 7}:
            raise ValueError("Incorrect serial panel")
        cases = [(rt, [rt]*5) for rt in ("clean", "pgd")]
    else:
        if len(y) != 2425 or len(set(y)) != 10:
            raise ValueError("Incorrect smaller-amplitude panel")
        cases = []
        for attack in cross.ATTACKS:
            cases += [(attack+"_same", ["res4_"+attack]*5), (attack+"_own", [n+"4_"+attack for n in cross.NAMES])]
    overview, tags, columns, classes = [], [], [], []
    for case, routes in cases:
        arrays = {}
        for m in methods:
            blocks = [values[rt, m] for rt in routes]
            tag = dict(dataset=dest.name, route=case, method=m, n=len(y))
            hits = {n: (v[n] == y)*100. for n, v in zip(cross.NAMES, blocks)}
            for label in sorted(set(y)):
                mask = y == label
                classes.append(dict(**{k: v for k, v in tag.items() if k != "n"},
                                    label=int(label), n=int(mask.sum()),
                                    **{k: int((a[mask] > 0).sum()) for k, a in hits.items()}))
            all_metrics = dict(**hits,
                               external=np.mean([hits[n] for n in cross.OTHERS], 0),
                               fresh=np.mean([hits[n] for n in cross.FRESH], 0))
            for key in ("ssim", "rmse", "edge_cos", "bright_iou", "linf", "displacement"):
                all_metrics[key] = np.mean([b[key] for b in blocks[1:]], 0)
            for key in ("cos", "rank"):
                cell = [v[n+"_"+key] for n, v in zip(cross.OTHERS, blocks[1:])]
                if key == "rank":
                    all_metrics["external_retrieval"] = (np.array(cell) == 1).mean(0)*100
                else:
                    all_metrics["external_cos"] = np.mean(cell, 0)
            arrays[m] = all_metrics
            overview.append(dict(**tag, **{k: round(float(a.mean()), 7) for k, a in all_metrics.items()}))
        for m in methods:
            if m == "raw":
                continue
            for key in ("res", "external", "fresh", "rmse", "ssim", "external_cos", "external_retrieval"):
                delta = arrays[m][key]-arrays["raw"][key]
                d = -delta if key == "rmse" else delta
                tags.append(dict(route=case, method=m, baseline="raw", n=len(y), metric=key,
                                 better=int((d > 0).sum()), worse=int((d < 0).sum())))
                columns.append(delta)
    tables.write(dest/"overview.csv", overview)
    tables.write(dest/"classes.csv", classes)
    tables.write(dest/"paired.csv", tables.effects(tags, columns, weights))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("names", nargs="+", choices=["half", "vehicle"])
    args = p.parse_args()
    for name in args.names:
        summarize(tables.DOC/"generalization"/args.tag/name)
