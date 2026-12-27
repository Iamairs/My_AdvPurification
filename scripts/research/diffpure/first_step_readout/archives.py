"""Join published predictions by chip ID. This script reads no image, feature cache, or model."""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[4]/"docs/research/diffpure"
SRC = DOC/"reference_mechanism/results"
FOUNDATION = DOC/"shared_restore/results/direct/primary/foundation"
OUT = DOC/"first_step_readout/results"
SEED = 28123
ROUTES = {"clean": "clean", "pgd": "res8_pgd", "aa": "res8_autoattack"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def save(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8", newline="\n")


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def draws(y):
    g = np.random.default_rng(SEED)
    parts = [np.flatnonzero(y == k) for k in np.unique(y)]
    return np.concatenate([g.choice(ids, (5000, len(ids))) for ids in parts], axis=1)


def diff(u, v, idx):
    d = u.astype(float)-v.astype(float)
    means = d[idx].mean(1)
    lo, hi = np.quantile(means, [.025, .975])
    return dict(delta=round(float(d.mean()), 8), low=round(float(lo), 8), high=round(float(hi), 8))


def paired(a, b, idx):
    return dict(n=len(a), hits=int(a.sum()), before=int(b.sum()), rescued=int((a & ~b).sum()),
                lost=int((~a & b).sum()), **diff(a*100, b*100, idx))


def align(rows, ids, y, field):
    grouped = {row["sample"]: (int(row["label"]), int(row[field])) for row in rows}
    if set(grouped) != set(ids) or len(grouped) != len(rows) or len(rows) != len(ids):
        raise ValueError(f"Unpaired prediction records for {field}")
    np.testing.assert_array_equal(y, [grouped[sid][0] for sid in ids])
    return np.array([grouped[sid][1] for sid in ids])


def main():
    first = SRC/"capacity_42026_items.csv"
    second = SRC/"matched_readers_capacity_items.csv"
    avg = FOUNDATION/"scores.csv"
    files = [first, second, avg, *(FOUNDATION/f"{k}.csv" for k in ROUTES.values())]
    hist = [r for r in read(first) if r["mode"] == "varied" and r["seed"] == "42026"
            and r["split"] == "test" and r["condition"] == "180"]
    mlp = [r for r in read(second) if r["model"] == "42026" and r["method"].startswith("large_varied_")]
    summary = {(r["route"], r["source"]): r for r in read(avg)}
    totals, contrasts, errors = [], [], []
    for rt, case in ROUTES.items():
        data = read(FOUNDATION/f"{case}.csv")
        anchors = [r for r in data if r["source"] == "single"]
        ids = [r["sample"] for r in anchors]
        y = np.array([int(r["label"]) for r in anchors])
        idx = draws(y)
        if len(set(ids)) != 2425 or not all(i.startswith("test/") for i in ids):
            raise ValueError("Check the SOC archive")
        preds = {}
        for q in (100, 180):
            group = [r for r in hist if r["actual"] == str(q) and r["route"] == rt]
            preds[f"image{q}"] = align(group, ids, y, "direct")
            preds[f"krr{q}"] = align(group, ids, y, "layer_4")
            items = [r for r in mlp if r["route"] == rt and r["method"] == f"large_varied_{q}_180"]
            preds[f"mlp{q}"] = align(items, ids, y, "mlp_2501")
        for source in ("single", "pair"):
            p = align([r for r in data if r["source"] == source], ids, y, "prediction")
            if int((p == y).sum()) != int(summary[case, source]["correct"]):
                raise ValueError("Changed historical performance")
            if source == "single":
                np.testing.assert_array_equal(p, preds["mlp100"])
            else:
                preds["pair100"] = p
        for key, pred in preds.items():
            w = Counter(pred.tolist())
            correct = pred == y
            totals.append(dict(route=rt, method=key, n=len(y), correct=int(correct.sum()), pct=round(100*correct.mean(), 5),
                               dominant=w.most_common(1)[0][0], most_common_count=max(w.values())))
            for k in np.unique(y):
                errors.append(dict(route=rt, method=key, label=k, n=int((y == k).sum()), predicted=w[int(k)],
                                   hits=int(((y == k) & correct).sum())))
        for a, b in (("mlp100", "image100"), ("mlp100", "krr100"), ("pair100", "mlp100"),
                     ("mlp180", "image180"), ("mlp100", "mlp180")):
            contrasts.append(dict(route=rt, method=a, baseline=b, **paired(preds[a] == y, preds[b] == y, idx)))
    write(OUT/"history.csv", totals)
    write(OUT/"history_paired.csv", contrasts)
    write(OUT/"history_classes.csv", errors)
    save("history.json", dict(stage="historical predictions only", model=42026, reader=2501, seed=SEED,
                              bootstrap=5000, script=sha(Path(__file__)),
                              files={p.relative_to(DOC).as_posix(): sha(p) for p in files}))
    print("verified independent archives for 3 x 2425 predictions", flush=True)


if __name__ == "__main__":
    main()
