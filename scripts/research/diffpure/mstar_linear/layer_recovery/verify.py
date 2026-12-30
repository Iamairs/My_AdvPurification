"""Independent standard-library checks of exported feature and frozen-tail results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from math import isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[5]
DOC = ROOT / "docs/research/diffpure/mstar_linear/layer_recovery"
DATA = DOC / "results"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, tol=1.e-7):
    check(isclose(float(a), float(b), abs_tol=tol, rel_tol=0), f"{a} != {b}")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def file_sha(file):
    return hashlib.sha256(file.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def read(name):
    return json.loads((DATA/(name+".json")).read_text(encoding="utf-8"))


def rows(name):
    with (DATA/(name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def hits(encoded):
    check(len(encoded) == 200 and set(encoded) <= set("0123456789"), "Malformed class string")
    return [int(v) == i % 10 for i, v in enumerate(encoded)]


def intersections(groups, predictions, rebuild):
    """Use per-ID exported values to distinguish separate averages from joint successes."""
    records = []
    cases = predictions["original"]
    eligible = [x and not a for x, a in zip(hits(cases["raw"]["x"]), hits(cases["raw"]["a"]), strict=True)]
    for stage, seq in cases.items():
        if stage == "raw":
            continue
        correct, clean = hits(seq["a"]), hits(seq["x"])
        for which in ("1", "2", "3", "4", "1234"):
            fits = [all(v["x_da"] > v["x_a"] and v["dist_x_da"] < v["dist_x_a"]
                        for v in (groups[stage, l][i] for l in which)) for i in range(200)]
            ids = {j for j, ok in enumerate(fits) if ok}
            recovered = {i for i in range(200) if eligible[i] and correct[i]}
            records.append(dict(stage=stage, layers=which, n=200, eligible=sum(eligible),
                                both_improved=len(ids), correct=sum(correct), recovered=len(recovered),
                                improved_and_correct=sum(correct[j] for j in ids),
                                improved_and_recovered=len(ids & recovered),
                                also_preserved_clean=sum(clean[j] for j in ids & recovered)))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    dest = DATA/"joint.csv"
    if rebuild:
        dest.write_bytes(out.getvalue().encode("utf-8"))
    check(dest.read_text(encoding="utf-8") == out.getvalue(), "Inconsistent intersection counts")


def verify(artwork=True, rebuild=False):
    report, predictions, tail = read("protocol"), read("predictions"), read("tail")
    identity = report["identity"]
    ids = identity["test_ids"]
    check(digest(ids) == identity["test_hash"] and len(set(ids)) == len(ids) == 200, "Unexpected cohort")
    check(digest(identity) == tail["observation"] and digest(predictions) == report["predictions"],
          "Experiments differ")
    for files in (identity["code"], report["recount"], tail["code"]):
        for path, value in files.items():
            check(file_sha(ROOT/path) == value, "Source mismatch "+path)
    for table, expected in dict(**report["tables"], tail=tail["table"]).items():
        check(file_sha(DATA/(table+".csv")) == expected, "Table mismatch "+table)
    check(len(identity["stages"]) == 14 and len(set(identity["fields"]["hashes"].values())) == 3,
          "Unexpected stages or repeated noise")
    old = DOC.parent/"results/first_geometry"
    prior = json.loads((old/"protocol.json").read_text(encoding="utf-8"))["protocol"]
    check(prior["test_ids"] == digest(ids) and prior["train_ids"] == identity["train_ids"]
          and prior["classifier"] == identity["reader"] and prior["test_field"] == identity["fields"]["hashes"]["main"]
          and prior["weights"] == identity["weights"]["shared"], "Different original experiment")
    with (old/"linear.csv").open(encoding="utf-8", newline="") as f:
        cos = {(r["stage"], r["layer"]): float(r["centered_cosine"]) for r in csv.DictReader(f)}
    for row in rows("trajectory"):
        seq = predictions["original"][row["stage"]]
        x, a = hits(seq["x"]), hits(seq["a"])
        close(sum(x), row["clean"])
        close(sum(a), row["attacked"])
        close(sum(i and not j for i, j in zip(x, a, strict=True)), row["lost"])
        close(sum(j and not i for i, j in zip(x, a, strict=True)), row["gained"])
        if "a2" in seq:
            close(sum(hits(seq["a2"])), row["independent"])
    decisions = rows("decisions")
    check(len(decisions) == len(predictions["nearest"]) == 168, "Incomplete nearest-neighbor analysis")
    for row in decisions:
        for key, series in predictions["nearest"]["/".join(row[k] for k in ("stage", "layer", "view"))].items():
            close(row[key], sum(hits(series)))
    groups = {}
    for row in rows("chips"):
        idx = int(row["index"])
        block = groups.setdefault((row["stage"], row["layer"]), [])
        check(idx == len(block), "Unexpected chip order")
        block.append({k: float(v) for k, v in row.items() if k not in ("stage", "layer", "index")})
    check(len(groups) == 56 and all(len(g) == 200 for g in groups.values()), "Missing observations")
    intersections(groups, predictions, rebuild)
    features = rows("features")
    check(len(features) == len({(r["stage"], r["layer"], r["view"]) for r in features}) == 168,
          "Missing layer or feature basis")
    for r in features:
        pair = r["stage"], r["layer"]
        close(r["delta"], float(r["x_da"])-float(r["x_a"]))
        close(r["near_gain"], float(r["dist_x_a"])-float(r["dist_x_da"]))
        close(r["dist_x_da_sq"], sum(float(r[k]) for k in ("dist_x_dx_sq", "dist_dx_da_sq", "interaction")))
        if r["view"] == "gap" and pair in cos:
            close(r["dx_da"], cos[pair])
            close(r["x_a"], cos["raw", r["layer"]])
        if r["view"] != "map":
            continue
        g = groups[pair]
        for k in g[0]:
            close(r[k], fmean(v[k] for v in g))
        close(r["both"], fmean(v["x_da"] > v["x_a"] and v["dist_x_da"] < v["dist_x_a"] for v in g))
        for v in g:
            close(v["dist_x_da"]**2, v["dist_x_dx"]**2 + v["dist_dx_da"]**2 + v["interaction"], 2.e-7)
    tail_rows = rows("tail")
    check(len(tail_rows) == 792 and len(tail["predictions"]) == 88, "Missing frozen-tail results")
    for row in tail_rows:
        tag, role, layer = (row[k] for k in ("stage", "role", "layer"))
        seq = tail["predictions"]["/".join((tag, role, layer))]
        check(seq["unchanged"] == predictions["original"][tag][role], "Changed unmodified tail")
        if layer == "4":
            check(seq["shuffle"] == seq["unchanged"] == seq["mean_only"], "Invalid pooling control")
        a, b = seq[row["intervention"]], seq[row["versus"]]
        close(row["correct"], sum(hits(a)))
        close(row["changed"], sum(i != j for i, j in zip(a, b, strict=True)))
        close(row["delta"], (sum(hits(a))-sum(hits(b)))/2)
    if artwork:
        figures = read("figures")
        check(figures["sample"] == identity["test_hash"] and figures["examples"] == ids[:3], "Unmatched examples")
        for name, expected in figures["sha256"].items():
            check(hashlib.sha256((DOC/"figures"/name).read_bytes()).hexdigest() == expected, "Figure mismatch")
    print("PASS 200 IDs, 11200 paired maps, 168 feature and retrieval conditions, 792 tail counts")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--rebuild-joint", action="store_true")
    opt = args.parse_args()
    verify(artwork=not opt.rebuild_joint, rebuild=opt.rebuild_joint)
