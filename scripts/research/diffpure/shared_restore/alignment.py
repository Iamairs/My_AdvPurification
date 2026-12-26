"""Did an edit actually move each observed image toward its own clean target?"""
from collections import defaultdict
import numpy as np

import tables

DEST = tables.DOC/"alignment"


def geometry(raw, output):
    """Recover dot products from per-image RMS values without storing image copies in Git."""
    a, b = raw["rmse"], output["rmse"]
    step = output["displacement"]
    if not (a.shape == b.shape == step.shape) or (a < 0).any() or (step < 0).any():
        raise ValueError("Invalid distances")
    dot = (a*a+step*step-b*b)*.5
    ok = a*step > 1e-5
    cos = np.divide(dot, a*step, out=np.zeros_like(dot), where=ok)
    # Metrics are rounded at six decimal places, not necessarily exactly Euclidean.
    if np.max(np.abs(cos)) > 1.005:
        raise ValueError("Incompatible input and output")
    return dot, np.clip(cos, -1, 1), ok


def improved(raw, output):
    global_ = (output["rmse"] < raw["rmse"]) & (output["ssim"] > raw["ssim"])
    near = ((output["stable_rmse"] < raw["stable_rmse"]) &
            (output["dark_rmse"] < raw["dark_rmse"]) &
            (output["contrast_rmse"] < raw["contrast_rmse"]))
    return global_, near


def summary(raw, output, readers, y):
    dot, cos, ok = geometry(raw, output)
    step = output["displacement"]
    optimal = float(dot.sum()/(step@step)) if step.sum() else 0.
    gain = (raw["rmse"]**2-output["rmse"]**2)
    global_, near = improved(raw, output)
    both = global_ & near
    corrected = {r: ((output[r] == y) & (raw[r] != y)) for r in readers}
    k = sum(corrected.values())
    return dict(n=len(y), defined=int(ok.sum()), cosine=round(float(cos[ok].mean()), 6) if ok.any() else "",
                oracle_factor=round(optimal, 6), mse_reduction=round(float(gain.mean()), 6),
                lower_rmse=int((gain > 0).sum()), global_better=int(global_.sum()),
                local_better=int(near.sum()), simultaneous=int(both.sum()),
                plus_bright=int((both & (output["bright_iou"] > raw["bright_iou"])).sum()),
                plus_edge=int((both & (output["edge_cos"] > raw["edge_cos"])).sum()),
                **{"fixed_"+r: int(v.sum()) for r, v in corrected.items()},
                **{"together_"+r: int((v & both).sum()) for r, v in corrected.items()},
                fixed_two=int((k >= 2).sum()), together_two=int(((k >= 2) & both).sum()))


def report(inputs, readers):
    output = []
    for rt, ids, samples in inputs:
        y = np.array([label for _, label in ids])
        for method, block in samples.items():
            if method == "raw" or rt == "clean":
                continue
            row = summary(samples["raw"], block, readers, y)
            output.append(dict(route=rt, method=method, **row))
    return output


def groups(ids, rows):
    items = defaultdict(dict)
    for (rt, method), vals in rows.items():
        items[rt][method] = vals
    for rt, block in items.items():
        yield rt, ids, block


def development():
    directory = tables.DOC
    readers = ("res",)
    ids, values = tables.collect(directory/"screen/items.csv", readers, n=413)
    for name in ("mixed_group_2601", "mixed_group_2601_pixel", "color_group_2601"):
        ident, part = tables.collect(directory/"development"/name/"items.csv", readers, n=413)
        if ident != ids or part.keys() & values.keys():
            raise ValueError("Development groups overlap or use different input IDs")
        values.update(part)
    tables.write(DEST/"development.csv", report(groups(ids, values), readers))


def baseline():
    readers = ("res", "mob")
    ids, values = tables.collect(tables.DOC/"baseline/items.csv", readers)
    tables.write(DEST/"baseline.csv", report(groups(ids, values), readers))


if __name__ == "__main__":
    development()
    baseline()
