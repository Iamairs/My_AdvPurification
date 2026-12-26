"""Paired effects of undoing a circular translation after restoration, in the same classifier frame."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import alignment
import cross_reader as cross
import tables


def read_rows(rows, ids, rt, methods, offsets):
    grouped = defaultdict(list)
    for row in rows:
        if row["route"] != rt:
            raise ValueError("Wrong archive source")
        grouped[row["method"], int(row["dy"]), int(row["dx"])].append(row)
    if set(grouped) != {(name, *offset) for name in methods for offset in offsets}:
        raise ValueError("Unexpected translation")
    data = {}
    for key, block in grouped.items():
        if [(r["sample"], int(r["label"])) for r in block] != ids:
            raise ValueError("Unpaired shifted outputs")
        metrics = (*tables.METRICS, *cross.NAMES, "field_rms", "relative_shift", "change_rms", "raw_error")
        values = {k: np.array([r[k] for r in block], dtype=float) for k in metrics}
        if not all(np.isfinite(v).all() for v in values.values()) or (key[1:] == (0, 0) and values["change_rms"].any()):
            raise ValueError("Invalid origin or nonfinite measurements")
        data[key] = values
    return data


def summarize(plan):
    directory = tables.DOC/"position"/plan["tag"]
    spec = json.loads((directory/"protocol.json").read_text(encoding="utf-8-sig"))
    complete = json.loads((directory/"complete.json").read_text(encoding="utf-8-sig"))
    group = next(r["group"] for r in plan["models"] if plan["primary"] in r["methods"])
    ids, values = cross.resolve(["foundation", group])
    y = np.array([k for _, k in ids])
    weights = tables.paired_weights(y)
    overview, tags, diffs, deltas = [], [], [], []
    for rt in spec["routes"]:
        path = directory/(rt+".csv")
        if hashlib.sha256(path.read_bytes()).hexdigest() != complete["hashes"][rt]:
            raise ValueError("Unexpected translated image table")
        blocks = read_rows(tables.read_rows(path), ids, rt, spec["methods"], spec["offsets"])
        original = values[rt, "raw"]
        reader = "mob" if rt.startswith("mob") else "res"
        for (method, dy, dx), output in blocks.items():
            zero = blocks[method, 0, 0]
            standard = values[rt, method]
            if not np.array_equal(output["raw_error"], original["rmse"]):
                raise ValueError("Mismatched paired source")
            if method == plan["low"] and (zero["field_rms"].any() or any(
                    not np.array_equal(zero[k], standard[k]) for k in (*tables.METRICS, *cross.NAMES))):
                raise ValueError("Low-time outputs changed with the field")
            full, near = alignment.improved(original, output)
            descriptions = dict(route=rt, method=method, dy=dy, dx=dx, n=len(y), source=reader)
            right = output[reader] == y
            external = np.mean([output[n] == y for n in cross.OTHERS], axis=0)*100
            row = dict(**descriptions, correct=int(right.sum()), external=round(float(external.mean()), 5),
                       five=int((full & near).sum()), fix_five=int((right & (original[reader] != y) & full & near).sum()),
                       switched=int((zero[reader] != output[reader]).sum()),
                       field_switched=int((standard[reader] != zero[reader]).sum()))
            for k in ("ssim", "rmse", "stable_rmse", "change_rms", "relative_shift", "field_rms"):
                row[k] = round(float(output[k].mean()), 7)
            overview.append(row)
            base = zero if (dy or dx) else standard
            effects = dict(accuracy=100.*(right.astype(float)-(base[reader] == y)),
                           external=external-np.mean([base[n] == y for n in cross.OTHERS], axis=0)*100,
                           rmse=output["rmse"]-base["rmse"], stable_rmse=output["stable_rmse"]-base["stable_rmse"])
            for k, diff in effects.items():
                tags.append(dict(**descriptions, change="translation" if (dy or dx) else "field", metric=k))
                diffs.append(diff)
        deltas.extend(tables.effects(tags, diffs, weights))
        tags, diffs = [], []
    tables.write(directory/"scores.csv", overview)
    tables.write(directory/"paired.csv", deltas)


if __name__ == "__main__":
    summarize(json.loads((tables.DOC.parents[4]/Path(sys.argv[1])).read_text(encoding="utf-8-sig")))
