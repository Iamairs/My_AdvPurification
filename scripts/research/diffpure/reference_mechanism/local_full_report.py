"""Evaluate the source, consumer and location of image correction on the same SOC samples."""
from collections import defaultdict

import numpy as np

from common import json_hash, read, read_csv, sha, write_rows
import local_full as run
from paired_readouts import draws, paired

READERS = ("resnet", "mobile")
METRICS = ("ssim", "rmse", "bright_iou", "edge_cos", "cos_resnet", "cos_mobile", "change", "linf", "paired_rms")
COMPARISONS = (("raw_15", "raw"), ("raw_15", "generated"), ("generated", "ddim"),
               ("end_06", "ddim"), ("end_06", "generated"), ("end_06", "raw_15"))


def groups():
    meta = read(run.DEST/"protocol.json")
    if meta["script"] != sha(run.__file__) or meta["methods"] != list(run.METHODS):
        raise ValueError("Invalid image protocol")
    archive = defaultdict(list)
    for r in read_csv(run.DEST/"items.csv"):
        archive[r["route"], r["method"]].append(r)
    if set(archive) != {(k, m) for k in run.ROUTES for m in run.METHODS}:
        raise ValueError("Missing or unexpected methods")
    for split, expected in (("full", 2425), ("outside", 2025)):
        truth = None
        for route in run.ROUTES:
            table = {}
            for method in run.METHODS:
                subset = [r for r in archive[route, method] if split == "full" or int(r["outside"]) == 1]
                ids = [r["sample"] for r in subset]
                if (len(set(ids)) != expected or len(ids) != expected
                        or json_hash(ids) != meta["split" if split == "full" else "outside"]):
                    raise ValueError("Misaligned sample list")
                values = {k: np.array([float(r[k]) for r in subset]) for k in subset[0]
                          if k not in ("sample", "method", "route")}
                if truth is None:
                    truth = values["label"]
                if not np.array_equal(truth, values["label"]) or not all(np.isfinite(v).all() for v in values.values()):
                    raise ValueError("Labels or measurements are invalid")
                if method != "raw" and not np.array_equal(values["reference"], table["raw"]["reference"]):
                    raise ValueError("The reference must be fixed across output methods")
                table[method] = values
            yield split, route, table, truth


def main():
    scores, comparisons, fidelity, errors, changes = [], [], [], [], []
    for split, route, table, y in groups():
        tag = dict(split=split, route=route)
        ix = draws(y, n=5000)
        ref = table["raw"]["reference"] == y
        scores.append(dict(**tag, reader="resnet", method="reference", n=len(y), correct=int(ref.sum()),
                           pct=round(100*float(ref.mean()), 4)))
        for method, v in table.items():
            fidelity.append(dict(**tag, method=method, n=len(y), **{k: round(float(v[k].mean()), 7) for k in METRICS}))
        for reader in READERS:
            hits = {m: v[reader] == y for m, v in table.items()}
            tests = list(COMPARISONS)
            if reader == "resnet":
                hits["reference"] = ref
                tests.extend((m, "reference") for m in ("generated", "raw_15", "end_06"))
            for method, v in table.items():
                target = hits[method]
                png = v["png_"+reader]
                for label, h in ((method, target), ("png_"+method, png == y)):
                    scores.append(dict(**tag, reader=reader, method=label, n=len(y), correct=int(h.sum()),
                                       pct=round(100*float(h.mean()), 4)))
                changes.append(dict(**tag, reader=reader, method=method, switches=int((png != v[reader]).sum()),
                                    **paired(png == y, target, ix)))
                for status, mask in (("hit", ref), ("miss", ~ref)):
                    raw = hits["raw"]
                    errors.append(dict(**tag, reader=reader, method=method, reference=status,
                                       n=int(mask.sum()), correct=int((target & mask).sum()),
                                       rescued=int((target & ~raw & mask).sum()), lost=int((~target & raw & mask).sum()),
                                       follows=int(((v[reader] == v["reference"]) & mask).sum())))
            for method, baseline in tests:
                comparisons.append(dict(**tag, reader=reader, method=method, baseline=baseline,
                                        **paired(hits[method], hits[baseline], ix)))
            print(split, route, reader, [int(hits[m].sum()) for m in run.METHODS], flush=True)
    for name, result in (("scores", scores), ("paired", comparisons), ("fidelity", fidelity),
                         ("reference", errors), ("quantization", changes)):
        write_rows(run.DEST/(name+".csv"), result)


if __name__ == "__main__":
    main()
