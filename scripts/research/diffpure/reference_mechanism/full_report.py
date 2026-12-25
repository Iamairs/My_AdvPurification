"""Paired SOC confirmation of fixed B3/B5 schedules, with and without the development cohorts."""
import sys

import numpy as np

from common import capture, read_csv, read, json_hash, write_rows
from full_images import DEST
from paired_readouts import draws, paired


def compute(partial=False):
    meta = read(DEST/"protocol.json")
    plans = ["ddim", "late"] if partial else ["ddim", "late", "ramp", "mlp"]
    previous = read_csv(capture.DOC/"fixed/test_images.csv")
    history = {(r["sample"], r["route"]): r for r in previous}
    expected = [r["sample"] for r in previous if r["route"] == "clean"]
    assert meta["split"] == json_hash(expected)
    archive = {}
    for plan in plans:
        records = read_csv(DEST/(plan+".csv"))
        if plan != "ddim":
            assert read(DEST/(plan+".json"))["protocol"] == json_hash(meta)
        for rt in meta["routes"]:
            subset = [r for r in records if r["route"] == rt]
            assert [r["sample"] for r in subset] == expected
            assert all(int(r["label"]) == int(history[r["sample"], rt]["label"]) for r in subset)
            assert all(r["method"] == plan for r in subset)
            archive[plan, rt] = subset
    scores, fidelity, differences, byclass, direction = [], [], [], [], []
    for split in ("full", "outside"):
        for route in meta["routes"]:
            table = {p: [r for r in archive[p, route] if split == "full" or r["outside"] == "1"] for p in plans}
            initial = table["ddim"]
            ids = [r["sample"] for r in initial]
            assert json_hash(ids) == meta["split" if split == "full" else "remain"]
            y = np.array([int(r["label"]) for r in initial])
            ix = draws(y, n=5000)
            for name in plans:
                assert [r["sample"] for r in table[name]] == ids
                if name != "mlp":
                    assert [r["reference"] for r in table[name]] == [r["reference"] for r in initial]
            def field(name, key):
                return np.array([float(r[key]) for r in table[name]])
            def old(key):
                return np.array([int(history[sid, route][key]) for sid in ids])
            tag = dict(split=split, route=route)
            for reader in ("resnet", "mobile"):
                results = {p: field(p, reader) for p in plans}
                if reader == "resnet":
                    results.update(reference=field("ddim", "reference"), endpoint=old("pred_edited"))
                    if "mlp" in plans:
                        results["mlp_reference"] = field("mlp", "reference")
                hits = {m: v == y for m, v in results.items()}
                for m, h in hits.items():
                    scores.append(dict(**tag, reader=reader, method=m, n=len(y), correct=int(h.sum()),
                                       pct=round(100*float(h.mean()), 4)))
                    for cls in np.unique(y):
                        mask = y == cls
                        byclass.append(dict(**tag, reader=reader, method=m, label=int(cls),
                                            n=int(mask.sum()), correct=int(h[mask].sum()),
                                            pct=round(100*float(h[mask].mean()), 4)))
                for m in plans[1:]:
                    for base in results:
                        if base == m:
                            continue
                        changes = int((results[m] != results[base]).sum())
                        differences.append(dict(**tag, reader=reader, method=m, baseline=base, switches=changes,
                                                **paired(hits[m], hits[base], ix)))
                    for group, mask in (("rescued", hits[m] & ~hits["ddim"]),
                                        ("lost", ~hits[m] & hits["ddim"]),
                                        ("always", hits[m] & hits["ddim"]), ("never", ~hits[m] & ~hits["ddim"])):
                        if not mask.any():
                            continue
                        row = dict(**tag, reader=reader, method=m, group=group, n=int(mask.sum()))
                        for k, s in (("rmse", -1), ("ssim", 1), ("paired_rms", -1), ("bright_iou", 1),
                                     ("edge_cos", 1), ("cos_resnet", 1), ("cos_mobile", 1)):
                            d = (field(m, k)-field("ddim", k))[mask]
                            row[k] = int((s*d > 0).sum())
                            row[k+"_delta"] = round(float(d.mean()), 7)
                        direction.append(row)
                print(split, route, reader, [f"{k}={int(v.sum())}" for k, v in hits.items()], flush=True)
            for m in plans:
                for reader in ("resnet", "mobile"):
                    raw = field(m, reader)
                    png = field(m, "png_"+reader)
                    differences.append(dict(**tag, reader=reader, method="png_"+m, baseline=m,
                                            switches=int((png != raw).sum()), **paired(png == y, raw == y, ix)))
                    scores.append(dict(**tag, reader=reader, method="png_"+m, n=len(y),
                                       correct=int((png == y).sum()), pct=round(100*float((png == y).mean()), 4)))
                for k in ("change", "rmse", "ssim", "bright_iou", "edge_cos", "cos_resnet", "cos_mobile", "paired_rms"):
                    v = field(m, k)
                    diff = v-field("ddim", k)
                    lo, hi = np.quantile(diff[ix].mean(1), [.025, .975])
                    fidelity.append(dict(**tag, method=m, metric=k, n=len(y), mean=round(float(v.mean()), 7),
                                         delta=round(float(diff.mean()), 7), lo=round(float(lo), 7),
                                         hi=round(float(hi), 7)))
    if not partial:
        write_rows(DEST/"scores.csv", scores)
        write_rows(DEST/"paired.csv", differences)
        write_rows(DEST/"fidelity.csv", fidelity)
        write_rows(DEST/"byclass.csv", byclass)
        write_rows(DEST/"transitions.csv", direction)


if __name__ == "__main__":
    compute("--partial" in sys.argv[1:])
