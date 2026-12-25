"""Cross-reader and per-class accounting from the five paired full-SOC routes."""
from collections import Counter, defaultdict
from statistics import mean

from common import paths, read, read_csv, write_rows
from local_full import DEST, METHODS, ROUTES


def table():
    raw = defaultdict(dict)
    for r in read_csv(DEST/"items.csv"):
        key = r["route"], r["sample"]
        if r["method"] in raw[key]:
            raise ValueError(f"Duplicated record {key}")
        raw[key][r["method"]] = r
    if len(raw) != 5*2425:
        raise ValueError("Incomplete paired test")
    labels = {}
    for (_, sample), records in raw.items():
        assert set(records) == set(METHODS)
        assert len({(r["label"], r["outside"], r["reference"]) for r in records.values()}) == 1
        label = int(records["raw"]["label"])
        if labels.setdefault(sample, label) != label:
            raise ValueError("Inconsistent label")
    if len(labels) != 2425:
        raise ValueError("Unexpected number of images")
    return raw


def metric(subset, reader, method, classes):
    match = [r[method] for r in subset]
    right = lambda q, k: q[k] == q["label"]
    lost = [q for q in match if right(q, "reference") and not right(q, reader)]
    gained = sum(not right(q, "reference") and right(q, reader) for q in match)
    wrong = Counter(int(q[reader]) for q in lost)
    other = "mobile" if reader == "resnet" else "resnet"
    wrong_id = min(wrong, key=lambda k: (-wrong[k], k)) if wrong else None
    return dict(n=len(match), reference=sum(right(q, "reference") for q in match),
                correct=sum(right(q, reader) for q in match), lost=len(lost), gained=gained,
                net_lost=len(lost)-gained, other_correct=sum(right(q, other) for q in lost),
                most_frequent_error=classes[wrong_id] if wrong else "", count=wrong[wrong_id],
                mean_ssim=round(mean(float(q["ssim"]) for q in match), 7))


def main():
    classes = read(paths.ROOT/"configs/research/diffpure/reference_mechanism/mstar.json")["classes"]
    raw = table()
    totals, match, pairs = [], [], []
    for split in ("full", "outside"):
        for route in ROUTES:
            records = [v for (k, _), v in raw.items() if k == route and (split == "full" or v["raw"]["outside"] == "1")]
            if len(records) != (2425 if split == "full" else 2025):
                raise ValueError("Wrong denominator")
            for method in METHODS:
                perclass = defaultdict(list)
                for c, name in enumerate(classes):
                    subset = [r for r in records if int(r["raw"]["label"]) == c]
                    assert subset
                    for reader in ("resnet", "mobile"):
                        result = metric(subset, reader, method, classes)
                        assert result["reference"]-result["correct"] == result["net_lost"]
                        totals.append(dict(split=split, route=route, reader=reader, method=method, name=name, **result))
                        perclass[reader].append(100*result["correct"]/result["n"])
                groups = Counter((r[method]["resnet"] == r[method]["label"], r[method]["mobile"] == r[method]["label"])
                                 for r in records)
                match.append(dict(split=split, route=route, method=method, n=len(records), both=groups[True, True],
                                  only_resnet=groups[True, False], only_mobile=groups[False, True],
                                  neither=groups[False, False], macro_resnet=round(mean(perclass["resnet"]), 5),
                                  macro_mobile=round(mean(perclass["mobile"]), 5)))
            for reader in ("resnet", "mobile"):
                for option in ("end_06", "raw_15"):
                    for status in ("all", "reference_right", "reference_wrong"):
                        block = [r for r in records if status == "all" or
                                 (r["raw"]["reference"] == r["raw"]["label"]) == (status == "reference_right")]
                        group = Counter((r["generated"][reader] == r["raw"]["label"], r[option][reader] == r["raw"]["label"])
                                        for r in block)
                        pairs.append(dict(split=split, route=route, reader=reader, status=status,
                                          method=option, baseline="generated", n=len(block), both=group[True, True],
                                          corrected=group[False, True], spoiled=group[True, False], neither=group[False, False]))
    for name, result in (("classes", totals), ("joint", match), ("locations", pairs)):
        write_rows(DEST/f"{name}.csv", result)


if __name__ == "__main__":
    main()
