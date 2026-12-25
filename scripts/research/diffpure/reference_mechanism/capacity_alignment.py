"""Separate denoiser training coverage and clean-only readout calibration on cached features."""
import argparse
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
import torch

from common import DOC, begin, fetch, json_hash, load, paths, read, read_csv, reg, ro, sha, write_rows
import capacity_report as report
from paired_readouts import draws

ct = report.ct
DEST = DOC/"capacity_alignment"
DRAWS = (6501, 6502, 6503)
SUBSETS = tuple(f"subset_{seed}" for seed in DRAWS)
METHODS = ("train_full", "centered", "affine", "dev_fit", *SUBSETS)
ROUTES = ("clean", "pgd", "aa")
CONTRASTS = (("centered", "train_full"), ("affine", "train_full"),
             ("dev_fit", "train_full"), ("dev_fit", "subset_mean"))


def subsample(train, desired, seed):
    generator = torch.Generator().manual_seed(seed)
    values = []
    for c, count in enumerate(desired.bincount(minlength=10)):
        available = torch.where(train == c)[0]
        if len(available) < count:
            raise ValueError("Too few class-matched training examples")
        values.append(available[torch.randperm(len(available), generator=generator)[:int(count)]])
    subset = torch.cat(values).sort().values
    if not torch.equal(train[subset].bincount(minlength=10), desired.bincount(minlength=10)):
        raise ValueError("Incorrect class counts")
    return subset


def calibrate(query, training, dev, method):
    """Use only the training and development distributions, never other query samples."""
    if method not in ("centered", "affine"):
        raise ValueError(method)
    residual = query-dev.mean(0)
    if method == "affine":
        def scale(v):
            return v.std(0, unbiased=False).clamp_min(1e-5)
        residual = residual/scale(dev)*scale(training)
    return residual+training.mean(0)


def geometry(model, layer, trained_y, head, group, inside=False):
    x = reg.select(group["stats"]["clean"], layer)
    y = group["y"]
    encoded = model.encode(x)
    similarities = encoded @ model.anchors.T
    if inside:
        similarities.fill_diagonal_(-torch.inf)
    near, idx = similarities.max(1)
    target = model(x)
    pred = head(target).argmax(1)
    counts = pred.bincount(minlength=10)
    return dict(n=len(y), correct=int((pred == y).sum()),
                rmse=float(group["error"]["clean"].mean()),
                mean_norm=float(encoded.mean(0).norm()), nearest_cos=float(near.mean()),
                same_class=int((trained_y[idx] == y).sum()), dominant=int(counts.argmax()),
                dominant_count=int(counts.max()), feature_variance=float(target.var(0, unbiased=False).mean()))


def data(meta, seed, mode, q, split):
    return load(ct.ROOT/"evaluation"/f"{mode}_{seed}_{q}_{split}.pt", [json_hash(meta), mode, q, split])


@torch.no_grad()
def evaluate(seed):
    spec = begin()
    info = read(DOC/"capacity.json")
    prefix = report.verify_run(info, seed)
    meta = read(DOC/(prefix+"eval.json"))
    train, dev = (fetch(spec, s, "clean") for s in ("train", "val"))
    head = paths.classifier(spec, "cpu").backbone.fc
    subsets = {f"subset_{s}": subsample(train["y"], dev["y"], s) for s in DRAWS}
    previous = {(r["mode"], int(r["actual"]), r["route"], r["sample"]): r
                for r in read_csv(DOC/(prefix+"items.csv")) if r["split"] == "test"}
    # The upstream protocol stores pilot IDs for train and val, but the readout uses both full splits.
    ids = dict(train=set(train["ids"]), val=set(dev["ids"]), test=set(spec["ids"]["test"]))
    if list(map(len, ids.values())) != [2334, 413, 2425] or len(set.union(*ids.values())) != 2334+413+2425:
        raise ValueError("Training, development and test identities must be disjoint")
    DEST.mkdir(exist_ok=True)
    tag = dict(seed=seed, evaluation=json_hash(meta), dev=json_hash(dev["ids"]), script=sha(__file__),
               readout=sha(ro.__file__), subset_seeds=list(DRAWS), methods=list(METHODS),
               subsets={k: json_hash([train["ids"][int(i)] for i in v]) for k, v in subsets.items()})
    paths.write_once(DEST/f"{seed}.json", tag)
    scores, items, diagnostics = [], [], []
    for mode in ct.MODES:
        for q in report.evaluation.LEVELS:
            parts = {s: data(meta, seed, mode, q, s) for s in ids}
            if any(set(g["ids"]) != ids[s] or len(g["ids"]) != len(ids[s]) for s, g in parts.items()):
                raise ValueError("Sample identities changed")
            for s, original in (("train", train), ("val", dev)):
                if parts[s]["ids"] != original["ids"] or not torch.equal(parts[s]["y"], original["y"]):
                    raise ValueError("Target and observation alignment failed")
            a, b = [parts[s]["stats"]["clean"] for s in ("train", "val")]
            test = parts["test"]
            y = test["y"]
            for layer in report.evaluation.LAYERS:
                block = dict(seed=seed, mode=mode, actual=q, layers=layer)
                def fit(x, target):
                    return ro.SemanticReference(reg.select(x, layer), target)
                full = fit(a, train["deep"][:, 0])
                models = dict(train_full=full, centered=full, affine=full, dev_fit=fit(b, dev["deep"][:, 0]))
                models.update({k: fit(a[idx], train["deep"][idx, 0]) for k, idx in subsets.items()})
                for s in parts:
                    diagnostics.append(dict(**block, split=s, **geometry(full, layer, train["y"], head,
                                                                        parts[s], inside=(s == "train"))))
                for route in ROUTES:
                    x = test["stats"][route]
                    predictions = {}
                    for name, model in models.items():
                        obs = calibrate(x, a, b, name) if name in ("centered", "affine") else x
                        logits = head(model(reg.select(obs, layer)))
                        if not torch.isfinite(logits).all():
                            raise ValueError("Non-finite prediction")
                        p = logits.argmax(1)
                        predictions[name] = p.tolist()
                        scores.append(dict(**block, route=route, method=name, n=len(y), correct=int((p == y).sum()),
                                           pct=round(100*int((p == y).sum())/len(y), 6)))
                    for i, sid in enumerate(test["ids"]):
                        old = previous[mode, q, route, sid]
                        if int(y[i]) != int(old["label"]) or predictions["train_full"][i] != int(old["layer_"+layer]):
                            raise ValueError("Original KRR scores changed")
                        items.append(dict(**block, route=route, sample=sid, label=int(y[i]),
                                          **{k: v[i] for k, v in predictions.items()}))
                print(seed, mode, q, layer, [r["pct"] for r in scores[-14:-7]], flush=True)
    for name, group in (("scores", scores), ("items", items), ("geometry", diagnostics)):
        write_rows(DEST/f"{seed}_{name}.csv", group)


def collect():
    truth = None
    packets = defaultdict(list)
    for seed in ct.SEEDS:
        if read(DEST/f"{seed}.json")["script"] != sha(__file__):
            raise ValueError("Calibration changed")
        groups = defaultdict(list)
        for r in read_csv(DEST/f"{seed}_items.csv"):
            if int(r["seed"]) != seed:
                raise ValueError("Unexpected seed")
            groups[r["mode"], r["actual"], r["layers"], r["route"]].append(r)
        if len(groups) != 24:
            raise ValueError("Missing groups")
        for key, block in groups.items():
            ordered = [(r["sample"], r["label"]) for r in block]
            if truth is None:
                truth = ordered
            if truth != ordered or len({s for s, _ in ordered}) != 2425 or len(block) != 2425:
                raise ValueError("Misaligned predictions")
            hits = {m: np.array([r[m] == r["label"] for r in block], dtype=float) for m in METHODS}
            hits["subset_mean"] = np.stack([hits[m] for m in SUBSETS]).mean(0)
            packets[key].append(hits)
    return packets, [int(y) for _, y in truth]


def summarize():
    table, y = collect()
    ix = draws(y, n=5000)
    scores, deltas = [], []
    for (mode, q, layer, route), block in table.items():
        if len(block) != 3:
            raise ValueError("Need three paired denoisers")
        tag = dict(mode=mode, actual=q, layers=layer, route=route, n=len(y))
        values = {k: 100*np.stack([p[k] for p in block]) for k in (*METHODS[:4], "subset_mean")}
        for name, v in values.items():
            avg = v.mean(1).tolist()
            scores.append(dict(**tag, method=name, pct=round(mean(avg), 6), sd=round(stdev(avg), 6)))
        for method, ref in CONTRASTS:
            delta = values[method]-values[ref]
            effects = delta.mean(1).tolist()
            lo, hi = np.quantile(delta.mean(0)[ix].mean(1), [.025, .975])
            deltas.append(dict(**tag, method=method, baseline=ref, net_pp=round(mean(effects), 6),
                               sd=round(stdev(effects), 6), lo=round(float(lo), 6), hi=round(float(hi), 6),
                               **{f"diff_{s}": round(v, 6) for s, v in zip(ct.SEEDS, effects)}))
    write_rows(DEST/"summary.csv", scores)
    write_rows(DEST/"paired.csv", deltas)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("seed", choices=[str(s) for s in ct.SEEDS]+["summary"])
    value = arg.parse_args().seed
    if value == "summary":
        summarize()
    else:
        evaluate(int(value))
