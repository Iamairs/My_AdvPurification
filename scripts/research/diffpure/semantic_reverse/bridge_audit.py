"""Cross-check post-hoc diagnostics with frozen scores, without accessing any models or images."""
import csv
from hashlib import sha256
import numpy as np

import bridge_tables as tables
from bridge_tables import ROOT, avg, digest, group, load_json, write, pilot


def read(name, field):
    folder = ROOT/name
    cfg = load_json(folder/"protocol.json")
    done = load_json(folder/"complete.json")
    source = folder/"items.csv"
    if (digest(cfg) != done["protocol"] or sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != done[field]):
        raise ValueError(f"{name} provenance changed")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        return cfg, list(csv.DictReader(stream))


def directional(ids, y, cases):
    cfg, records = read("direction_gpu", "items")
    table = group(records, ("route", "reader", "method"), ids, y)
    summary = []
    draws = pilot.bootstrap(y)
    for rt, r in (("pgd", "res"), ("old", "other")):
        d = {name: v for (source, reader, name), v in table.items() if source == rt and reader == r}
        for name, old in (("B", "B"), ("C", "C"), ("target_000", "base"), ("target_100", "base")):
            ref = cases["clean" if name == "target_100" else rt, old]
            np.testing.assert_array_equal(d[name]["pred"], ref[r])
            np.testing.assert_allclose(d[name]["rmse"], ref["rmse"], atol=1e-5, rtol=2e-6)
            np.testing.assert_allclose(d[name]["gap"], ref[r+"_gap"], atol=2e-4, rtol=2e-5)
        for pct in cfg["interpolation"]:
            row = d[f"target_{pct:03d}"]
            np.testing.assert_allclose(row["size"], row["ideal_size"]*pct/100, atol=1e-5, rtol=2e-6)
        for a, b in (("C", "B"), ("C_matched", "B_matched"), ("target_matched", "C_matched"), ("target_C_size", "C")):
            if (a, b) != ("C", "B"):
                np.testing.assert_allclose(d[a]["size"], d[b]["size"], atol=1e-5, rtol=2e-6)
            for k in ("size", "gap", "distance", "cosine", "projection", "rmse"):
                summary.append(dict(route=rt, method=a, baseline=b, metric=k, n=len(y),
                                    **pilot.interval(d[a][k]-d[b][k], draws)))
    write("direction_paired", summary)


def compare_time(ids, y, cases, paths):
    cfg, saved = read("timing", "table")
    groups = group(saved, ("route", "method", "step"), ids, y)
    results = []
    for rt in tables.ROUTES:
        for info in cfg["factors"]:
            k = str(info["step"])
            untrained = groups[rt, "base", k]
            expected = info["residual_fraction"]*cases[rt, "raw"]["rmse"]
            np.testing.assert_allclose(untrained["ideal_input"], expected, atol=2e-5, rtol=2e-6)
            for m in tables.MAIN:
                record = untrained if m == "base" else paths[rt, m, k]
                before_clip = info["x0_error_scale"]*np.sqrt(record["eps_loss"])
                if (record["paired_x0"] > before_clip+5e-5).any():
                    raise ValueError("Clipping cannot increase paired distance")
                if k == "1":
                    np.testing.assert_allclose(record["free_x0"], record["paired_x0"], atol=5e-4, rtol=0)
                results.append(dict(route=rt, method=m, step=int(k), n=len(y), ideal_input=avg(expected),
                                     eps_loss=avg(record["eps_loss"]), preclip=avg(before_clip),
                                     paired_x0=avg(record["paired_x0"]), free_x0=avg(record["free_x0"]),
                                     free_clean=avg(record["free_clean"]),
                                     paired_gain=avg(untrained["paired_x0"]-record["paired_x0"]),
                                     free_gain=avg(untrained["free_x0"]-record["free_x0"]),
                                     state_gap=avg(record["state_gap"]) if m != "base" else ""))
    write("scaled_trajectory", results)


def effects(ids, y, cases):
    cfg, records = read("effects", "items")
    table = group(records, ("route", "method", "baseline"), ids, y)
    if len(table) != len(cfg["controls"])*len(tables.ROUTES):
        raise ValueError("Incomplete intervention effects")
    for (rt, m, base), values in table.items():
        np.testing.assert_allclose(values["rmse_gain"], cases[rt, base]["rmse"]-cases[rt, m]["rmse"],
                                   rtol=1e-4, atol=2e-5)
        if rt == "clean":
            np.testing.assert_array_equal(values["edit_delta"], np.zeros_like(y))
        if (values["along"] > values["edit"]+1e-6).any():
            raise ValueError("Invalid projected distance")


if __name__ == "__main__":
    ids, y, cases, refs, paths, methods = tables.paired_input()
    directional(ids, y, cases)
    compare_time(ids, y, cases, paths)
    effects(ids, y, cases)
    print("verified", len(cases), "frozen groups,", len(paths), "trained path observations per chip")
