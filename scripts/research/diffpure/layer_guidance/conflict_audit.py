"""E0: quantify complementarity and test a fixed hard-choice control on archived decisions."""
import csv
from pathlib import Path

DOC = Path(__file__).resolve().parents[4] / "docs/research/diffpure/layer_guidance"
ROUTES = {"clean": 2425, "pgd": 2425, "aa": 2425, "witness": 416}


def read(name):
    rows = {}
    with (DOC / "v2/results" / name).open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["route"] not in ROUTES:
                continue
            key = r["route"], r["sample"]
            if key in rows:
                raise ValueError(f"Duplicate row {key}")
            rows[key] = r
    return rows


def summarize(route, rows):
    n = len(rows)
    if n != ROUTES[route]:
        raise ValueError(f"Incomplete {route}")
    counts = dict(both=0, bank_only=0, ddim_only=0, neither=0, disagree=0,
                  shrink=0, outside_pair_correct=0, lost_both=0, hard=0, saved=0, harmed=0)
    pos, neg = [], []
    for r in rows:
        y, bank, ddim, pred = (int(r[k]) for k in ("label", "selected", "ddim", "shrink"))
        w = float(r["weight"])
        if not (0 <= w <= 1 and all(0 <= k < 10 for k in (y, bank, ddim, pred))):
            raise ValueError("Invalid prediction or weight")
        # Use the same scalar as image interpolation, without accessing the true class.
        hard = bank if w >= .5 else ddim
        b, d = bank == y, ddim == y
        group = (("neither", "ddim_only"), ("bank_only", "both"))[b][d]
        counts[group] += 1
        counts["disagree"] += bank != ddim
        counts["shrink"] += pred == y
        counts["outside_pair_correct"] += pred == y and not (b or d)
        counts["lost_both"] += pred != y and b and d
        counts["hard"] += hard == y
        counts["saved"] += pred == y and hard != y
        counts["harmed"] += pred != y and hard == y
        if b != d:
            (pos if b else neg).append(w)
    pairs = len(pos)*len(neg)
    auc = (sum((a > b) + .5*(a == b) for a in pos for b in neg) / pairs) if pairs else None
    oracle = n - counts["neither"]
    if counts["hard"] + counts["saved"] - counts["harmed"] != counts["shrink"]:
        raise ValueError("Paired totals disagree")
    return dict(route=route, n=n, **counts, choice_ceiling=oracle,
                choice_gap=oracle-counts["shrink"], weight_auc=round(auc, 5) if auc is not None else "")


def main():
    base = read("witness_images.csv")
    new = read("shrink_images.csv")
    if base.keys() != new.keys():
        raise ValueError("Mismatched cohorts")
    clean = {sid: r["label"] for (k, sid), r in base.items() if k == "clean"}
    for key, r in base.items():
        if (clean.get(key[1]) != r["label"] or
                any(r[k] != new[key][k] for k in ("continuous", "label"))):
            raise ValueError(f"Changed label or decision for {key}")
    rows = [summarize(route, [{**r, **new[key]} for key, r in base.items() if key[0] == route])
            for route in ROUTES]
    target = DOC / "v3/results/conflict.csv"
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
