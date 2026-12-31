"""Reproduce the tables using the committed per-image scores and NumPy alone."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np

DOC = Path(__file__).resolve().parents[4] / "docs/research/diffpure/paired_displacement"


def read(path):
    pack = json.loads(gzip.decompress(path.read_bytes()))
    info = json.loads(path.with_suffix("").read_text(encoding="utf-8-sig"))
    assert list(pack) == info["routes"] and len(set(info["ids"])) == 200
    assert not set(info["ids"]).intersection(info["inputs"].get("excluded", []))
    return info, pack


def save(name, rows):
    with (DOC / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def weights(y):
    rng = np.random.default_rng(20270101)
    w = np.zeros((5000, len(y)), dtype=float)
    for k in range(10):
        ids = np.flatnonzero(y == k)
        assert len(ids) == 20
        w[:, ids] = rng.multinomial(20, [0.05] * 20, size=len(w))
    return w / len(y)


def interval(delta, w):
    draws = np.einsum("ij,j->i", w, delta)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(delta.mean()), float(low), float(high)


def summarize(path, detail, overall, paired, checks):
    info, pack = read(path)
    y = np.array(info["labels"])
    w = weights(y)
    case = path.name.split(".")[0]
    clean = pack["clean"]["views"]
    readers = list(clean["raw"]["pred"])
    sources = {}
    for key, row in pack.items():
        src = key.split("/")[0] if "/" in key else "resnet18"
        if key != "clean":
            sources[key] = src
            v = np.array(row["views"]["mean"]["proj"], float)
            keep = np.isfinite(v)
            g = np.array(row["g"])[keep]
            h = np.array(row["h"])[keep]
            checks.append(
                dict(
                    case=case,
                    route=key,
                    n=int(keep.sum()),
                    g=g.mean(),
                    h=h.mean(),
                    true=v[keep].mean(),
                    corr=np.corrcoef(g, v[keep])[0, 1],
                    mae=abs(g - v[keep]).mean(),
                    constant_mae=abs({70: 0.15, 100: 0.11, 180: 0.18}[info["level"]] - v[keep]).mean(),
                )
            )
        for name, val in row["views"].items():
            for reader in readers:
                ok = np.array(val["pred"][reader]) == y
                before = np.array(row["views"]["raw"]["pred"][reader]) == y
                original = np.array(clean["raw"]["pred"][reader]) == y
                lost = original & ~before
                better = np.array(val["rmse"]) < row["views"]["raw"]["rmse"]
                detail.append(
                    dict(
                        case=case,
                        route=key,
                        reader=reader,
                        method=name,
                        n=len(y),
                        correct=int(ok.sum()),
                        original=int(original.sum()),
                        attacked_wrong=int(lost.sum()),
                        recovered=int((ok & lost).sum()),
                        joint=int((ok & lost & better).sum()),
                        spoilt=int((before & ~ok).sum()),
                        closer=int(better.sum()),
                        rmse=np.mean(val["rmse"]),
                        ssim=np.mean(val["ssim"]),
                        edge=np.mean(val["edge_cos"]),
                        iou=np.mean(val.get("bright_iou", [0])) if "bright_iou" in val else "",
                        projection=np.nanmean(np.array(val["proj"], float)) if key != "clean" else "",
                    )
                )
    main = [(k, r) for k, r in sources.items() if not k.endswith("/cw")]
    groups = {"source": main}
    if len(readers) > 1:
        groups["other"] = [(k, r) for k, s in main for r in readers if s != r]
        for r in readers:
            groups["transfer_" + r] = [(k, r) for k, s in main if s != r]
        if len(main) < len(sources):
            groups["cw"] = [(k, s) for k, s in sources.items() if k.endswith("/cw")]
    for role, rows in groups.items():
        stats = {}

        def acc(name, seq):
            return np.array([np.array(pack[k]["views"][name]["pred"][r]) == y for k, r in seq])

        clean_rows = [("clean", r) for r in sorted(set(r for _, r in rows))]
        clean_ok = acc("raw", clean_rows)
        lost = acc("raw", [("clean", r) for k, r in rows]) & ~acc("raw", rows)
        for name in clean:
            ok = acc(name, rows)
            preserved = acc(name, clean_rows)

            def metric(view, attr):
                return np.array([pack[k]["views"][view][attr] for k, r in rows], float)

            better = metric(name, "rmse") < metric("raw", "rmse")
            stats[name] = dict(
                acc=100.0 * ok.mean(0),
                rmse=metric(name, "rmse").mean(0),
                ssim=metric(name, "ssim").mean(0),
                clean=100.0 * preserved.mean(0),
            )
            overall.append(
                dict(
                    case=case,
                    role=role,
                    method=name,
                    n=ok.size,
                    correct=int(ok.sum()),
                    acc=100 * ok.mean(),
                    clean_n=preserved.size,
                    clean_correct=int(preserved.sum()),
                    clean_orig=int(clean_ok.sum()),
                    clean_spoilt=int((clean_ok & ~preserved).sum()),
                    lost=int(lost.sum()),
                    recovered=int((ok & lost).sum()),
                    joint=int((ok & lost & better).sum()),
                    closer=int(better.sum()),
                    rmse=metric(name, "rmse").mean(),
                    ssim=metric(name, "ssim").mean(),
                    edge=metric(name, "edge_cos").mean(),
                    iou=metric(name, "bright_iou").mean() if len(readers) > 1 else "",
                    projection=np.nanmean(metric(name, "proj")),
                )
            )
        for a, b in [(a, "base") for a in stats if a != "base"] + [
            (a, b)
            for a in ("ours", "ind_fixed", "magnitude")
            for b in stats
            if b not in (a, "base", "raw", "other")
        ]:
            if role not in ("source", "other") and (a != "ind_fixed" or b != "base"):
                continue
            record = dict(case=case, role=role, a=a, b=b)
            for k in stats[a]:
                for suffix, num in zip(("", "_lo", "_hi"), interval(stats[a][k] - stats[b][k], w)):
                    record[k + suffix] = num
            paired.append(record)


if __name__ == "__main__":
    tables = {k: [] for k in ("detail", "overall", "paired", "response")}
    for file in sorted((DOC / "results").glob("*.json.gz")):
        summarize(file, *tables.values())
    for name, rows in tables.items():
        save(name, rows)
