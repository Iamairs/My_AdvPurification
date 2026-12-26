"""Count how often a correct internal decision coexists with useful grayscale recovery on the same input."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

import alignment
import cross_reader as cross
import freeze
import joint_evidence
import rollup
import tables


def events(labels, clean, raw, output, readers, predicted):
    """The very same reader must be harmed, become correct and get closer to the paired clean feature."""
    valid = np.array([clean[n] == labels for n in readers])
    before = np.array([raw[n] == labels for n in readers])
    after = np.array([output[n] == labels for n in readers])
    closer = np.array([output[n+"_cos"] > raw[n+"_cos"] for n in readers])
    same = np.array([output[n+"_rank"] == 1 for n in readers])
    better_rank = np.array([output[n+"_rank"] < raw[n+"_rank"] for n in readers])
    global_, near = alignment.improved(raw, output)
    five = global_ & near
    harmed = valid & ~before & (raw["rmse"] > 0)
    repairs = harmed & after
    strict = repairs & closer & five
    lost = before & ~after
    right = predicted == labels
    unchanged = raw["rmse"] == 0
    return dict(direct=right, unchanged=unchanged, five=five, direct_five=right & five,
                damaged=harmed.any(0), direct_damaged=harmed.any(0) & right,
                repaired=repairs.any(0), repaired_if_direct=repairs.any(0) & right,
                strict=strict.any(0), strict_if_direct=strict.any(0) & right,
                strict_if_direct_wrong=strict.any(0) & ~right,
                strict_top1=(strict & same).any(0), strict_rank_gain=(strict & better_rank).any(0),
                damaged_two=harmed.sum(0) >= 2, repaired_two=repairs.sum(0) >= 2,
                strict_two=strict.sum(0) >= 2, strict_three=strict.sum(0) >= 3, lost_any=lost.any(0),
                strict_no_loss=strict.any(0) & ~lost.any(0),
                strict_two_no_loss=(strict.sum(0) >= 2) & ~lost.any(0),
                available_four=before.sum(0) == 4, kept_four=(after & before).sum(0) == 4)


def readout(folder, route, ids, source):
    rows = [r for r in tables.read_rows(folder/(route+".csv")) if r["source"] == source]
    if [(r["sample"], int(r["label"])) for r in rows] != ids or any(r["route"] != route for r in rows):
        raise ValueError("Unpaired direct classifications")
    scores = [r for r in tables.read_rows(folder/"scores.csv") if r["route"] == route and r["source"] == source]
    pred = np.array([int(r["prediction"]) for r in rows])
    if len(scores) != 1 or int(scores[0]["correct"]) != sum(p == y for p, (_, y) in zip(pred, ids)):
        raise ValueError("Direct classification discrepancy")
    return pred


def joined(ids, values, methods, folder):
    labels = np.array([v for _, v in ids])
    clean = values["clean", "raw"]
    rows = []
    for route in cross.ROUTES[1:]:
        raw = values[route, "raw"]
        source = route.split("8_")[0]
        direct = {k: readout(folder, route, ids, k) for k in set(methods.values())}
        for m, head in methods.items():
            z = values[route, m]
            for label, readers in (("source", (source,)), ("external4", cross.OTHERS), ("fresh3", cross.FRESH)):
                flags = events(labels, clean, raw, z, readers, direct[head])
                if label != "source":
                    check = joint_evidence.events(labels, clean, raw, z, readers)
                    if not (np.array_equal(check["repaired_once"], flags["strict"]) and
                            np.array_equal(check["repaired_twice"], flags["strict_two"])):
                        raise ValueError("Different repaired-image event")
                amounts = {key: int(v.sum()) for key, v in flags.items()}
                if len(readers) < 4:
                    amounts["available_four"] = amounts["kept_four"] = ""
                rows.append(dict(route=route, readers=label, method=m, reference=head, n=len(labels), **amounts))
    return rows


def main(plan):
    if plan != freeze.primary(plan["source"]):
        raise ValueError("Use the frozen primary selection")
    folder = tables.DOC/"direct"/plan["tag"]/"selected"
    meta, done = [freeze.read(folder/key) for key in ("protocol.json", "complete.json")]
    if (meta["plan"] != rollup.digest(plan) or rollup.digest(meta) != done["protocol"] or
            done["scores"] != hashlib.sha256((folder/"scores.csv").read_bytes()).hexdigest()):
        raise ValueError("Invalid descriptor summary")
    root = cross.DEST/plan["tag"]
    report = freeze.read(root/"verified.json")
    if report["plan"] != meta["plan"]:
        raise ValueError("Results refer to another model")
    entry = next(v for v in plan["models"] if v["group"] == "selected")
    methods = {m: {"self": "low", "pair": "pair"}[entry["methods"][m]["source"]]
               for m in (plan["early"], plan["low"], plan["recognition"]) if m in entry["methods"]}
    ids, values = cross.resolve(["foundation", "selected"])
    rows = joined(ids, values, methods, folder)
    tables.write(root/"handoff.csv", rows)
    print("verified conditions", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    main(freeze.read(tables.DOC.parents[4]/p.parse_args().plan))
