"""One versus two observations on the same DDIM endpoint, aligned by image identity."""
from collections import defaultdict

import numpy as np

from common import DOC, json_hash, read, read_csv, sha, write_rows
import local_full as previous
import pair_endpoints as run
from paired_readouts import draws, paired

READERS = ("reference", "resnet", "mobile", "png_resnet", "png_mobile")
METRICS = ("ssim", "rmse", "bright_iou", "edge_cos", "cos_resnet", "cos_mobile",
           "change", "paired_rms", "input_change")
COMPARISONS = (("pair2", "single"), ("mean2", "single"), ("pair2", "mean2"))


def groups():
    protocol = read(run.DEST/"protocol.json")
    local = read(previous.DEST/"protocol.json")
    if (protocol["script"] != sha(run.__file__) or protocol["code"] != sha(run.correction.__file__)
            or protocol["local"] != json_hash(local) or protocol["methods"] != list(run.MODES)
            or protocol["source"] != json_hash(read(DOC/"condition_pairs.json"))
            or protocol["nfe"] != dict(single=21, mean2=22, pair2=22)):
        raise ValueError("Incompatible endpoint protocol")
    archive, base = defaultdict(list), defaultdict(list)
    for r in read_csv(run.DEST/"items.csv"):
        archive[r["route"], r["method"]].append(r)
    for r in read_csv(previous.DEST/"items.csv"):
        if r["method"] in ("raw", "end_06", "ddim"):
            base[r["route"], r["method"]].append(r)
    if set(archive) != {(k, m) for k in previous.ROUTES for m in run.MODES}:
        raise ValueError("Missing or unexpected methods")
    if sum(int(r["prior_disagreement"]) for v in archive.values() for r in v) > 3:
        raise ValueError("Check prior predictions")
    for split, expected in (("full", 2425), ("outside", 2025)):
        truth = None
        for route in previous.ROUTES:
            table = {}
            for method in (*run.MODES, "raw", "end_06", "ddim"):
                block = (archive if method in run.MODES else base)[route, method]
                subset = [r for r in block if split == "full" or r["outside"] == "1"]
                ids = [r["sample"] for r in subset]
                if (len(set(ids)) != expected or len(ids) != expected
                        or json_hash(ids) != protocol["split" if split == "full" else "outside"]):
                    raise ValueError(f"Misaligned {method} samples")
                v = {k: np.array([float(r[k]) for r in subset]) for k in subset[0]
                     if k not in ("sample", "method", "route")}
                if truth is None:
                    truth = v["label"]
                if not np.array_equal(truth, v["label"]) or not all(np.isfinite(a).all() for a in v.values()):
                    raise ValueError("Labels or measurements are invalid")
                if not all(np.isin(v[k], np.arange(10)).all() for k in READERS):
                    raise ValueError("Prediction outside label space")
                table[method] = v
            if any(not np.array_equal(table["single"][k], table["end_06"][k]) for k in READERS):
                raise ValueError("Single baseline changed")
            for k in METRICS:
                # The earlier experiment measures change from the original input.
                if k != "change":
                    np.testing.assert_allclose(table["single"][k],
                                               table["end_06"]["change" if k == "input_change" else k],
                                               atol=1e-5, rtol=0)
            yield split, route, table, truth


def main():
    scores, comparisons, fidelity, errors, changes, joint = [], [], [], [], [], []
    for split, route, table, y in groups():
        tag = dict(split=split, route=route)
        ix = draws(y, n=5000)
        for method in run.MODES:
            values = table[method]
            fidelity.append(dict(**tag, method=method, n=len(y),
                                 **{k: round(float(values[k].mean()), 7) for k in METRICS}))
            r, m = (values[k] == y for k in ("resnet", "mobile"))
            joint.append(dict(**tag, method=method, n=len(y), both=int((r & m).sum()),
                              only_resnet=int((r & ~m).sum()), only_mobile=int((~r & m).sum()),
                              neither=int((~r & ~m).sum())))
        for reader in READERS:
            hits = {m: v[reader] == y for m, v in table.items()}
            for method in run.MODES:
                target, v = hits[method], table[method]
                row = dict(**tag, reader=reader, method=method)
                scores.append(dict(**row, n=len(y), correct=int(target.sum()), pct=round(100*float(target.mean()), 4)))
                if reader not in ("resnet", "mobile"):
                    continue
                png = v["png_"+reader]
                changes.append(dict(**row, switches=int((png != v[reader]).sum()), **paired(png == y, target, ix)))
                ref = v["reference"] == y
                for status, mask in (("hit", ref), ("miss", ~ref)):
                    errors.append(dict(**row, reference=status, n=int(mask.sum()), correct=int((target & mask).sum()),
                                       rescued=int((target & ~hits["raw"] & mask).sum()),
                                       lost=int((~target & hits["raw"] & mask).sum()),
                                       follows=int(((v[reader] == v["reference"]) & mask).sum())))
                for other in ("raw", "ddim", "reference"):
                    baseline = ref if other == "reference" else hits[other]
                    comparisons.append(dict(**row, baseline=other, **paired(target, baseline, ix)))
            for method, baseline in COMPARISONS:
                comparisons.append(dict(**tag, reader=reader, method=method, baseline=baseline,
                                        **paired(hits[method], hits[baseline], ix)))
            if reader in ("resnet", "mobile"):
                print(split, route, reader, [int(hits[m].sum()) for m in run.MODES], flush=True)
    for name, result in (("scores", scores), ("paired", comparisons), ("fidelity", fidelity),
                         ("reference", errors), ("quantization", changes), ("joint", joint)):
        write_rows(run.DEST/(name+".csv"), result)


if __name__ == "__main__":
    main()
