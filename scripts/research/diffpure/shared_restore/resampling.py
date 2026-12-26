"""Audit SOC acquisition differences. No geometry, labels, or metadata enter the image paths."""
from collections import Counter
import numpy as np

import study as s
import catalog
import tables

DEST = s.DOC/"acquisition"


def resolutions(spec):
    rows = []
    for split_name in ("train", "val", "test"):
        ds = s.paths.split(spec, split_name)
        for r in ds.records:
            with (s.paths.RAW/r["source"]).open("rb") as stream:
                hdr = catalog.header(stream.read(4096))
            shape = f"{hdr['NumberOfRows']}x{hdr['NumberOfColumns']}"
            rows.append(dict(sample=r["output"], split=split_name, name=r["class"],
                             label=ds.class_to_idx[r["class"]], grid=shape))
    return rows


def results(rows):
    if len(set(r["sample"] for r in rows)) != 2334+413+2425:
        raise ValueError("Nonunique records")
    stats = []
    grids = sorted(set(r["grid"] for r in rows))
    for grid in grids:
        for i in range(10):
            group = [r for r in rows if r["label"] == i and r["grid"] == grid]
            if group:
                hist = Counter(r["split"] for r in group)
                stats.append(dict(grid=grid, label=i, name=group[0]["name"],
                                  **{k: hist[k] for k in ("train", "val", "test")}))
    upper = {r["grid"]: max(a["train"] for a in stats if a["grid"] == r["grid"]) for r in stats}
    tied = {k: [r["label"] for r in stats if r["grid"] == k and r["train"] == v] for k, v in upper.items()}
    out = []
    for split in ("train", "val", "test"):
        for grid in grids:
            group = [r for r in rows if r["grid"] == grid and r["split"] == split]
            hits = sum((r["label"] in tied[grid])/len(tied[grid]) for r in group)
            out.append(dict(split=split, grid=grid, samples=len(group), correct=round(hits, 6),
                            tied_classes=" ".join(map(str, tied[grid])), possible=len({r["label"] for r in group})))
    return stats, out


def describe(rows):
    # Old predictions only. Restrict a diagnostic to visually identical display grids.
    mapping = {r["sample"]:r for r in rows if r["split"] == "test"}
    ids, values = tables.collect(s.DOC/"baseline/items.csv", ("res", "mob", "pair_reference"))
    labels = np.array([label for _, label in ids])
    grid = np.array([mapping[sid]["grid"] for sid, _ in ids])
    by = []
    for (rt, method), vals in values.items():
        if method not in ("raw", "dual_pair", "shared_pair"):
            continue
        for g in sorted(set(grid)):
            selected = grid == g
            by.append(dict(route=rt, method=method, grid=g, n=int(selected.sum()),
                           **{name: int((vals[name][selected] == labels[selected]).sum())
                              for name in ("res", "mob", "pair_reference")}))
    return by


if __name__ == "__main__":
    settings = s.setup("cpu")
    records = resolutions(settings)
    counts, table = results(records)
    s.write_rows(DEST/"grids.csv", records)
    s.write_rows(DEST/"counts.csv", counts)
    s.write_rows(DEST/"metadata_only.csv", table)
    s.write_rows(DEST/"by_grid.csv", describe(records))
    s.paths.write_once(DEST/"protocol.json", dict(data=settings["splits"], records=s.json_hash(records),
                       grouping="original raw grid, diagnostic only", code=s.signatures(__file__, catalog.__file__)))
    for split in ("train", "val", "test"):
        print(split, sum(r["correct"] for r in table if r["split"] == split))
