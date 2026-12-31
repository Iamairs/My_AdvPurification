"""Separate field-dependent error from the change that repeats across two matched draws."""
from __future__ import annotations

import numpy as np
import torch

from .....common.artifacts import atomic_json, file_hash
from ..spatial import audit
from . import evaluate as ev, model, moments as mo, protocol as p, report


def partition(a, b, w=8):
    """An identity, including flat windows. 'shared' is allowed to be negative."""
    def energy(x, y):
        return (x*y).flatten(1).mean(1).numpy()
    a, b = [v.double()*255 for v in (a, b)]
    x, y = [mo.tiles(v, w).mean(1) for v in (a, b)]
    total = .5*(energy(a, a)+energy(b, b))
    changing, shared = .5*energy(a-b, a-b), energy(a, b)
    m_changing, m_shared = .5*energy(x-y, x-y), energy(x, y)
    np.testing.assert_allclose(changing+shared, total, rtol=1e-10, atol=1e-9)
    return dict(total=total, changing=changing, shared=shared,
                mean_changing=m_changing, mean_shared=m_shared,
                detail_changing=changing-m_changing, detail_shared=shared-m_shared)


@torch.no_grad()
def summarize(cfg):
    a, b = (p.read_json(p.RESULTS/key/"protocol.json") for key in ("test", "repeat"))
    if (a["runs"] != b["runs"] or a["common"]["fields"] == b["common"]["fields"]
            or any(a["common"][k] != b["common"][k] for k in ("ids", "labels", "groups", "readers"))):
        raise ValueError("Need two matched fields")
    seeds = [item["common"]["seed"] for item in (a, b)]
    if seeds != [101010, 106010]:
        raise ValueError("Unexpected fields")

    def read(method, group, index):
        spec, images = ev.read(cfg, "test", method, 120, seeds[index], group)
        report.check_alignment((a, b)[index]["common"], spec)
        if a["runs"][method+"_120"]["weights"] != spec["weights"]:
            raise ValueError("Incorrect EMA")
        return images["output"].double()
    x = read("raw", "clean", 0)
    experiment, per_chip, paired = [], [], []
    reference = {}
    draws = audit.indices(len(x))
    for method in model.METHODS:
        clean = [read(method, "clean", i) for i in range(2)]
        entries = dict(clean=[partition(*(v-x for v in clean))], fixed=[], response=[])
        for group in a["common"]["groups"]:
            if group == "clean":
                continue
            out = [read(method, group, i) for i in range(2)]
            entries["fixed"].append(partition(*(v-x for v in out)))
            entries["response"].append(partition(*(v-c for v, c in zip(out, clean, strict=True))))
        for key, groups in entries.items():
            agg = {name: np.mean([g[name] for g in groups], axis=0) for name in groups[0]}
            row = dict(model=method, target=key, n=len(x), groups=len(groups),
                       **{k: v.mean() for k, v in agg.items()})
            experiment.append(row)
            for i in range(len(x)):
                per_chip.append(dict(model=method, target=key, index=i, **{k: v[i] for k, v in agg.items()}))
            if method == "direct":
                reference[key] = agg
            else:
                for metric, vector in agg.items():
                    paired.append(dict(first="direct", second=method, target=key, metric=metric,
                                       **audit.interval(vector-reference[key][metric], draws)))
            print(method, key, *(round(row[k], 3) for k in ("total", "changing", "shared")))
    dest = p.RESULTS/"fields"
    p.save_csv(dest/"summary.csv", experiment)
    p.save_csv(dest/"chips.csv", per_chip)
    p.save_csv(dest/"intervals.csv", paired)
    atomic_json(dest/"protocol.json", dict(code=file_hash(__file__), test=a["details"], repeat=b["details"],
                fields=[item["common"]["fields"] for item in (a, b)], n=len(x), seeds=seeds,
                unit="gray levels squared", window=8, bootstrap=a["bootstrap"],
                note="two-draw decomposition; the cross-product can be negative per image"))
