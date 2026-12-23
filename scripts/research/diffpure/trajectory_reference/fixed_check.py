"""Independently recount the image CSVs and pair the two noise draws by ID."""
import csv
from pathlib import Path

DEST = Path(__file__).resolve().parents[4]/"docs/research/diffpure/trajectory_reference/results/fixed"


def rows(stage, name):
    with (DEST/f"{stage}_{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, records):
    with (DEST/f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def correct(row, method):
    return row["pred_"+method] == row["label"]


def check(stage, n):
    images = rows(stage, "images")
    groups = {r: {} for r in ("clean", "pgd", "aa")}
    for row in images:
        group = groups[row["route"]]
        assert row["sample"] not in group
        group[row["sample"]] = row
        branch = "edited" if float(row["radius"]) > 0 else "ddim"
        assert row["pred_"+branch] == row["pred_gated"]
        assert 0 < float(row["delta"]) <= float(row["peak"]) <= 6.001
    for group in groups.values():
        assert len(group) == n and group.keys() == groups["clean"].keys()
        assert all(r["label"] == groups["clean"][sid]["label"] for sid, r in group.items())
    for line in rows(stage, "summary"):
        group = groups[line["route"]]
        assert int(line["n"]) == n
        assert int(line["correct"]) == sum(correct(r, line["method"]) for r in group.values())
    for line in rows(stage, "paired"):
        group = groups[line["route"]]
        diffs = [correct(r, line["method"])-correct(r, line["reference"]) for r in group.values()]
        assert (diffs.count(1), diffs.count(-1), sum(diffs)) == tuple(
            int(line[k]) for k in ("gain", "loss", "net"))
    return groups


def main():
    test, repeat = check("test", 2425), check("repeat", 200)
    changes, stability = [], []
    for route, group in test.items():
        second = repeat[route]
        assert list(second) == list(group)[:200]
        assert all(r["label"] == group[k]["label"] for k, r in second.items())
        for end in (True, False):
            for ref in (True, False):
                subset = [r for r in group.values()
                          if correct(r, "ddim") == end and correct(r, "joint") == ref]
                changes.append(dict(route=route, ddim_correct=end, reference_correct=ref, n=len(subset),
                                    edited_correct=sum(correct(r, "edited") for r in subset),
                                    gated_correct=sum(correct(r, "gated") for r in subset)))
        for method in ("ddim", "joint", "edited", "gated"):
            a = [correct(group[k], method) for k in second]
            b = [correct(row, method) for row in second.values()]
            changed = sum(row["pred_"+method] != group[k]["pred_"+method] for k, row in second.items())
            stability.append(dict(route=route, method=method, n=len(second), original=sum(a),
                                  repeat=sum(b), both=sum(x and y for x, y in zip(a, b)),
                                  changed_label=changed))
    write("outcomes", changes)
    write("noise", stability)


if __name__ == "__main__":
    main()
