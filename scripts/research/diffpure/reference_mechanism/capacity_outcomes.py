"""Count paired changes in reference, endpoint classification and display-domain fidelity."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[4]/"docs/research/diffpure/reference_mechanism/results"
DEST = RESULTS/"capacity_endpoint"
ROUTES = ("clean", "res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack")
READERS = ("resnet", "mobile")


def index(folder, methods):
    table = defaultdict(dict)
    with (RESULTS/folder/"items.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["method"] not in methods:
                continue
            group = table[r["route"], r["method"]]
            if r["sample"] in group:
                raise ValueError(f"Duplicated item {r['sample']}")
            group[r["sample"]] = r
    if set(table) != {(rt, m) for rt in ROUTES for m in methods}:
        raise ValueError(f"Unexpected groups in {folder}")
    return table


def paired_data():
    old, new = (index(folder, ("pair2",)) for folder in ("pair_endpoints", "capacity_endpoint"))
    original = index("local_full", ("raw", "ddim"))
    names = list(new["clean", "pair2"])
    if len(names) != 2425:
        raise ValueError("Missing SOC test examples")
    truth = [(s, new["clean", "pair2"][s]["label"], new["clean", "pair2"][s]["outside"]) for s in names]
    for table in (old, new, original):
        for group in table.values():
            if [(s, r["label"], r["outside"]) for s, r in group.items()] != truth:
                raise ValueError("Mismatched identities, labels or subsets")
    return names, {rt: [dict(old=old[rt, "pair2"][s], new=new[rt, "pair2"][s],
                            raw=original[rt, "raw"][s], ddim=original[rt, "ddim"][s])
                        for s in names] for rt in ROUTES}


def hit(item, method, col):
    return item[method][col] == item[method]["label"]


def transition(item, col, start="old"):
    return ("miss", "hit")[hit(item, start, col)]+"_"+("miss", "hit")[hit(item, "new", col)]


def tabulate(records):
    comparisons, classes, common_errors = [], [], []
    for rt, images in records.items():
        labels = sorted({r["new"]["sample"].split("/")[1] for r in images})
        if len(labels) != 10:
            raise ValueError("Missing vehicle type")
        # Compare readers on exactly the same images that both previously got wrong.
        for ref in ("miss_hit", "hit_hit", "hit_miss", "miss_miss"):
            subset = [t for t in images if transition(t, "reference") == ref]
            failures = [t for t in subset if not any(hit(t, "old", k) for k in READERS)]
            counts = defaultdict(int)
            for item in failures:
                counts[tuple(hit(item, "new", k) for k in READERS)] += 1
            common_errors.append(dict(route=rt, reference=ref, n=len(subset), both_wrong_before=len(failures),
                                      both_correct=counts[True, True], only_resnet=counts[True, False],
                                      only_mobile=counts[False, True], neither=counts[False, False]))
        for reader in READERS:
            bins = defaultdict(list)
            for item in images:
                bins[transition(item, "reference"), transition(item, reader)].append(item)
            for (ref, image), group in sorted(bins.items()):
                def improved(metric):
                    direction = -1 if metric == "rmse" else 1
                    return sum(direction*(float(t["new"][metric])-float(t["old"][metric])) > 0 for t in group)
                metrics = ("ssim", "rmse", "edge_cos", "bright_iou", "cos_resnet", "cos_mobile")
                comparisons.append(dict(route=rt, reader=reader, reference=ref, endpoint=image, n=len(group),
                                        **{k+"_better": improved(k) for k in metrics}))
            for label in labels:
                group = [r for r in images if r["new"]["sample"].split("/")[1] == label]
                old, new, raw = [sum(hit(t, m, reader) for t in group) for m in ("old", "new", "raw")]
                gain = sum(transition(t, reader) == "miss_hit" for t in group)
                loss = sum(transition(t, reader) == "hit_miss" for t in group)
                fixed = sum(transition(t, reader, "raw") == "miss_hit" for t in group)
                harmed = sum(transition(t, reader, "raw") == "hit_miss" for t in group)
                if old+gain-loss != new or raw+fixed-harmed != new:
                    raise ValueError("Broken paired decomposition")
                classes.append(dict(route=rt, reader=reader, name=label, n=len(group), native=old, updated=new,
                                    rescued=gain, spoiled=loss, net=new-old, raw=raw, raw_rescued=fixed, raw_spoiled=harmed))
    return comparisons, classes, common_errors


def examples(names, records):
    r, m = READERS
    # Subgroups are descriptive. No example or true label changes any prediction.
    cases = (
        ("res8_pgd", "首步参考和 R 末图同时纠正",
         lambda t: transition(t, "reference") == transition(t, r) == "miss_hit"),
        ("res8_pgd", "新参考判错，R 末图跟随同一错误",
         lambda t: not hit(t, "new", "reference") and t["new"][r] == t["new"]["reference"]),
        ("mob8_pgd", "参考和 R 末图纠正，M 仍然读错",
         lambda t: transition(t, "reference") == transition(t, r) == "miss_hit"
         and transition(t, m) == "miss_miss"),
        ("clean", "干净图原本正确，新参考和 R 末图都错",
         lambda t: transition(t, r, "raw") == "hit_miss" and not hit(t, "new", "reference")),
    )
    selected = []
    for rt, title, mask in cases:
        choices = [(float(t["new"]["change"]), names[i], i) for i, t in enumerate(records[rt]) if mask(t)]
        if not choices:
            raise ValueError(f"Empty case group {title}")
        midpoint = median(v[0] for v in choices)
        change, sid, i = min(choices, key=lambda v: (abs(v[0]-midpoint), v[1]))
        detail = records[rt][i]
        selected.append(dict(route=rt, title=title, sample=sid, index=i, n=len(choices), change=change,
                             median=midpoint, label=detail["new"]["label"], amplification=32,
                             **{a+"_"+k: detail[a][k] for a in ("old", "new") for k in ("reference", r, m)}))
    return selected


def main(check=False):
    ids, data = paired_data()
    decisions, classes, failures = tabulate(data)
    for name, result in (("transitions", decisions), ("classes", classes), ("common_errors", failures),
                         ("examples", examples(ids, data))):
        path = DEST/(name+".csv")
        if check:
            with path.open(encoding="utf-8-sig", newline="") as f:
                if list(csv.DictReader(f)) != [{k: str(v) for k, v in t.items()} for t in result]:
                    raise ValueError(f"Inconsistent paired counts in {path}")
        else:
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(result)
        print(name, len(result))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true")
    main(arg.parse_args().check)
