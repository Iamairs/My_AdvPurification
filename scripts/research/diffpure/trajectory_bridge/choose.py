"""Freeze the development-only comparison and the independent-reader test manifest."""
import json
import hashlib
from pathlib import Path

import pair_tables as pt

LEVELS = (20, 40, 120)
TRAINED = ("direct75", "bridge75", "roll75")
METHODS = ("q90", "q50", "q90_15", "q50_15", "late")
EXPECTED = {
    *(f"{group}_{level}" for group in ("prior", *TRAINED) for level in LEVELS),
    "prior_180_single", "clean_120", "direct_120", "bridge_120",
    *(f"old_{name}_120{tail}" for name in ("b0", "d0", "d1") for tail in ("", "_sde")),
}


def rank(rows, readers):
    """Use only the student-trajectory group to choose its guidance and level."""
    scores = {(r["model"], r["method"], r["route"]): r for r in rows}
    strict = {(r["model"], r["method"], r["route"], r["reader"]): int(r["strict"]) for r in readers}
    candidates = []
    for level in LEVELS:
        model = f"roll75_{level}"
        for method in METHODS:
            c, p, q = (scores[model, method, rt] for rt in ("clean", "pgd", "old"))
            eligible = True
            for rt, reader, row, slack in (("clean", "res", c, 2), ("clean", "other", c, 2),
                                            ("pgd", "res", p, 3), ("old", "other", q, 3)):
                if int(row[reader])+slack < int(scores["prior_180_single", "fit", rt][reader]):
                    eligible = False
            sp = strict[model, method, "pgd", "res"]
            so = strict[model, method, "old", "other"]
            candidates.append(dict(model=model, method=method, level=level, eligible=int(eligible),
                                   current=int(p["res"]), previous=int(q["other"]),
                                   clean_current=int(c["res"]), clean_previous=int(c["other"]),
                                   strict_current=sp, strict_previous=so, n=int(c["n"]),
                                   total=min(int(p["res"]), int(q["other"])),
                                   worst_strict=min(sp, so), combined_strict=sp+so,
                                   min_clean=min(int(c["res"]), int(c["other"])),
                                   pair_total=int(p["res"])+int(q["other"])))
    # If none meet both historical references, test the strongest diagnostic challenger without claiming a win.
    def key(r):
        if r["eligible"]:
            return (1, r["worst_strict"], r["combined_strict"], r["total"], r["min_clean"], r["pair_total"])
        return (0, r["total"], r["min_clean"], r["pair_total"], r["worst_strict"], r["combined_strict"])
    return sorted(candidates, key=key, reverse=True)


def plan():
    dev = pt.DOC/"tables/dev"
    files = [dev/f"{name}.csv" for name in ("summary", "readers", "reference", "trajectory")]
    rows, readers = [pt.csv_rows(f) for f in files[:2]]
    keys = [(r["model"], r["method"], r["route"]) for r in rows]
    if len(set(keys)) != len(keys) or {k[0] for k in keys} != EXPECTED or {int(r["n"]) for r in rows} != {253}:
        raise ValueError("Missing or repeated development comparisons")
    for group in EXPECTED:
        for route in ("pgd", "clean", "old"):
            expected = {"raw", "plain", "fit"}
            if not (group.startswith("old_") or group == "prior_180_single"):
                expected.update((*METHODS, "zero", "zero_15", "fit15"))
                if not group.startswith("prior_"):
                    expected.update(("b1", "b2"))
            if {k[1] for k in keys if k[0] == group and k[2] == route} != expected:
                raise ValueError(f"{group} incomplete {route}")
    order = rank(rows, readers)
    choice = order[0]
    level, method = choice["level"], choice["method"]
    methods = ["plain", "fit", "zero", "q90", "q50", "fit15", "zero_15", "q90_15", "q50_15"]
    reference = dict(methods=["plain", "fit"], late=False)
    groups = {"prior_180": dict(main=reference, transfer=reference)}
    for group in ("prior", *TRAINED):
        main = dict(methods=methods, late=True)
        cross = None
        if group in ("roll75", "bridge75"):
            cross = dict(methods=list(dict.fromkeys(["plain", "fit", "q90"]+([] if method == "late" else [method]))),
                         late=method == "late")
        groups[f"{group}_{level}"] = dict(main=main, transfer=cross)
    split = json.dumps(pt.read(pt.DOC/"splits/dev.json"), ensure_ascii=False, sort_keys=True)
    return dict(chosen=choice, groups=groups, inputs={f.name: pt.sha(f) for f in files},
                selector=pt.sha(Path(__file__)), calibration=hashlib.sha256(split.encode()).hexdigest()), order


if __name__ == "__main__":
    cfg, table = plan()
    dest = pt.DOC/"test_plan.json"
    if dest.exists() and pt.read(dest) != cfg:
        raise ValueError("Test plan has already been frozen")
    pt.write(pt.DOC/"tables/dev/candidates.csv", table)
    dest.write_text(json.dumps(cfg, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps(cfg["chosen"]))
