"""Drop-in level choice using only the predeclared 100 validation examples."""
from __future__ import annotations

from .....common.artifacts import atomic_json, file_hash
from . import evaluate as ev, protocol as p, report


def choose(options, rows):
    by_id = {row["run"]: row for row in rows}
    threshold = by_id["direct_120"]["origin"]-options["accuracy_margin"]
    result = {}
    for method in ev.METHODS:
        available = [by_id[method+"_"+str(t)] for t in options["levels"]]
        qualifying = [r for r in available if r["origin"] >= threshold-1.e-12]
        if qualifying:
            pick = max(qualifying, key=lambda r: (r["ssim"], r["origin"]))
        else:
            pick = max(available, key=lambda r: (r["origin"], r["ssim"]))
        result[method] = dict(run=pick["run"], feasible=bool(qualifying), accuracy=pick["origin"], ssim=pick["ssim"])
    return dict(minimum=threshold, selection=result)


def lock(cfg):
    options = cfg["local_preconditioning"]
    runs = [("raw", 120)]+[(method, level) for method in ev.METHODS for level in options["levels"]]
    folder = p.RESULTS/"pilot_levels"
    rows = report.summarize(cfg, "pilot", runs, options["validation_seed"], folder.name)
    from . import structure
    structure.cache_parts(cfg, "pilot", runs, options["validation_seed"], folder.name)
    selection = choose(options, rows)
    key = dict(**selection, split="pilot", n=rows[0]["n"], inputs=file_hash(folder/"chips.csv.gz"))
    path = folder/"levels.json"
    if path.exists() and p.read_json(path) != key:
        raise ValueError("Pilot selection changed")
    atomic_json(path, key)
    print(key, flush=True)
