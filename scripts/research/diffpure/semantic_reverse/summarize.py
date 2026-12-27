"""Audit denominators, summarize paired interventions, and check shared outputs across runs."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[4]/"docs/research/diffpure/semantic_reverse/results"
SEED = 27135
KEYS = ("rmse", "ssim", "stable_rmse", "dark_rmse", "contrast_rmse")
COUNT = {"endpoint": 413, "reverse_180": 413, "cross": 100, "noise": 100, "texture": 100,
         "power": 100, "coupled": 100}


def rows(stem):
    with (DOC/(stem+".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(stem, records):
    with (DOC/(stem+".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def read(name):
    group = defaultdict(list)
    for r in rows(name+"/items"):
        group[r["route"], r["method"]].append(r)
    scores = rows(name+"/scores")
    assert len(group) == len(scores) == len({(r["route"], r["method"]) for r in scores})
    out = {}
    for summary in scores:
        key = summary["route"], summary["method"]
        data = group[key]
        ids = [r["sample"] for r in data]
        assert len(set(ids)) == len(ids) == int(summary["n"]) == COUNT[name]
        assert all(i.startswith("val/") for i in ids)
        cols = {k: np.array([float(r[k]) for r in data]) for k in data[0] if k not in ("sample", "route", "method")}
        for reader in ("res", "other", "mob"):
            if reader in cols:
                cols[reader] = (cols[reader] == cols["label"]).astype(float)
                assert cols[reader].sum() == int(summary[reader])
        for k in KEYS:
            assert abs(cols[k].mean()-float(summary[k])) < 2e-6
        cols["ids"] = ids
        out[key] = cols
    return out


def interval(values, draws):
    means = values[draws].mean(1)
    lo, hi = np.quantile(means, [.025, .975])
    return dict(delta=round(float(values.mean()), 8), low=round(float(lo), 8), high=round(float(hi), 8))


def bootstrap(labels):
    rng = np.random.default_rng(SEED)
    by_label = [np.where(labels == v)[0] for v in np.unique(labels)]
    return np.concatenate([rng.choice(ids, (5000, len(ids))) for ids in by_label], 1)


def paired(groups):
    controls = {"endpoint": ["own", "within1", "within2", "within3", "ideal", "between"],
                "reverse_180": ["ddim_pair", "early_pair", "blur_pair", "first_pair", "last_pair", "within_pair"],
                "cross": ["early_pair_pp", "early_pair_cp", "early_pair_pc", "early_pair_cc"],
                "noise": ["single_180_pair", "anti_180_pair", "anti_20_pair", "double_180_pair"],
                "texture": ["anti_mean", "anti_first", "anti_roll", "anti_sign"],
                "power": ["mean", "within", "between", "rms_mean", "raw_mean"],
                "coupled": ["first_pair", "rms_mean_pair", "coupled_power_pair", "coupled_mean_pair"]}
    pairs, rates = [], []
    raw = {413: (groups["endpoint"], "raw"), 100: (groups["noise"], "raw")}
    for name, data in groups.items():
        anchor, key = raw[COUNT[name]]
        clean = anchor["clean", key]
        draws = bootstrap(clean["label"])
        for (rt, method), vals in data.items():
            inp = anchor[rt, key]
            assert clean["ids"] == vals["ids"] == inp["ids"]
            np.testing.assert_array_equal(vals["label"], clean["label"])
            five = np.logical_and.reduce([(vals[k] < inp[k] if k != "ssim" else vals[k] > inp[k]) for k in KEYS])
            for reader in ("res", "other"):
                damaged = (clean[reader] == 1) & (inp[reader] == 0)
                hit = vals[reader] == 1
                rates.append(dict(study=name, route=rt, method=method, reader=reader, n=len(hit),
                                  gained=int((hit & (inp[reader] == 0)).sum()),
                                  lost=int((~hit & (inp[reader] == 1)).sum()), damaged=int(damaged.sum()),
                                  five=int(five.sum()), repaired_and_five=int((five & damaged & hit).sum())))
            root, *others = controls[name]
            if method not in others:
                continue
            before = data[rt, root]
            for k in ("res", "other", "mob", *KEYS):
                if k not in vals:
                    continue
                scale = 100 if k in ("res", "other", "mob") else 1
                pairs.append(dict(study=name, route=rt, baseline=root, method=method, metric=k, n=len(five),
                                  **interval(scale*(vals[k]-before[k]), draws)))
    write("paired", pairs)
    write("changes", rates)


def verify(groups):
    for rt in ("clean", "pgd", "old"):
        for method in ("first", "mean", "rms_mean"):
            for suffix in ("", "_pair"):
                a = groups["coupled"][rt, method+suffix]
                b = groups["power"][rt, method+suffix]
                for k in ("res", "other", "mob", *KEYS):
                    np.testing.assert_allclose(a[k], b[k], atol=1e-6, rtol=0)
        own = groups["endpoint"][rt, "own"]
        for n in range(1, 4):
            alt = groups["endpoint"][rt, "within"+str(n)]
            mask = (own["predicted"] == own["label"]) & (alt["predicted"] == own["label"])
            key = "other" if rt == "old" else "res"
            print(rt, n, mask.sum(), int(own[key][mask].sum()), int(alt[key][mask].sum()))
    assert max(float(r["mismatch"]) for r in rows("coupled/trace")) < 2e-5
    print("verified", sum(len(g) for g in groups.values()), "paired groups")


if __name__ == "__main__":
    data = {n: read(n) for n in COUNT}
    verify(data)
    paired(data)
