"""Paired validation comparisons, preserving the original 413 development examples and controls."""
import numpy as np

import alignment
import study as s
import tables
import trajectory_eval as run


def study():
    ids, foundation = tables.collect(tables.DOC/"foundation/items.csv", ("res", "other"), n=413)
    y = np.array([label for sid, label in ids])
    weights = tables.paired_weights(y)
    rows, values, names = [], {}, {}
    for mode in run.MODES:
        dest = run.DEST/run.run_name(mode)
        cfg, done = [s.read(dest/f"{k}.json") for k in ("protocol", "complete")]
        variants = run.methods(mode, True)
        if (cfg["plan"] != s.sha(run.train.PLAN) or cfg["options"] != variants or cfg["code"] != run.code()
                or done["protocol"] != s.json_hash(cfg) or done["n"] != len(ids)*3*len(variants)
                or any(s.sha(dest/f"{k}.csv") != h for k, h in done["hashes"].items())):
            raise ValueError(f"Different or incomplete development results for {mode}")
        current, stats = tables.collect(dest/"items.csv", ("res", "other"), n=413,
                                         metrics=(*tables.METRICS, "linf"))
        queries, vectors = tables.collect(dest/"estimates.csv", ("first", "last"), n=413, metrics=())
        if (current != ids or queries != ids or set(stats) != set(vectors)
                or set(stats) != {(rt, m) for rt in ("clean", "pgd", "old") for m in variants}):
            raise ValueError("Incomplete paired estimates")
        times = {(v["method"], int(v["batch"])): float(v["per_image_ms"])
                 for v in tables.read_rows(dest/"latency.csv")}
        for name, config in variants.items():
            names[name] = next(iter(variants))
            for route in ("clean", "pgd", "old"):
                base = foundation[route, "raw"]
                v = stats[route, name]
                head = vectors[route, name]
                reader = "other" if route == "old" else "res"
                correct, before = v[reader] == y, base[reader] == y
                full, local = alignment.improved(base, v)
                joint = full & local & correct & ~before
                direct, last = head["first"] == y, head["last"] == y
                if max(v["linf"]) > 8.001:
                    raise ValueError("Over budget")
                values[route, name] = dict(correct=correct, five=full & local, joint=joint,
                                           rmse=v["rmse"], ssim=v["ssim"], stable_rmse=v["stable_rmse"])
                rows.append(dict(mode=mode, method=name, route=route, **config, n=len(y),
                                 correct=int(correct.sum()), gained=int((correct & ~before).sum()),
                                 lost=int((before & ~correct).sum()), five=int((full & local).sum()),
                                 joint=int(joint.sum()), first=int(direct.sum()), last=int(last.sum()),
                                 direct_joint=int((direct & joint).sum()), direct_loss=int((direct & ~last).sum()),
                                 direct_gain=int((last & ~direct).sum()),
                                 **{k: round(float(v[k].mean()), 6) for k in tables.METRICS},
                                 max_shift=float(max(v["linf"])), ms1=round(times[name, 1], 4),
                                 ms10=round(times[name, s.BS], 4)))
    tags, columns = [], []
    for method, original in names.items():
        for ref in dict.fromkeys(("iso_low", original)):
            if method == ref:
                continue
            for rt in ("clean", "pgd", "old"):
                for key, a in values[rt, method].items():
                    b = values[rt, ref][key]
                    diff = a.astype(float)-b.astype(float)
                    if key in ("correct", "joint", "five"):
                        diff *= 100
                    delta = -diff if key.endswith("rmse") else diff
                    tags.append(dict(method=method, reference=ref, route=rt, metric=key,
                                     better=int((delta > 0).sum()), worse=int((delta < 0).sum()), n=len(ids)))
                    columns.append(diff)
    result = []
    for name in names:
        a, b, c = [next(v for v in rows if v["method"] == name and v["route"] == rt)
                   for rt in ("clean", "pgd", "old")]
        result.append(dict(method=name, primary=name == names[name], clean=a["correct"], eligible=a["correct"] >= 409,
                           clean_rmse=a["rmse"], current=b["correct"], previous=c["correct"],
                           current_joint=b["joint"], previous_joint=c["joint"],
                           current_five=b["five"], previous_five=c["five"], ms10=a["ms10"]))
    tables.write(run.DEST/"overview.csv", result)
    tables.write(run.DEST/"scores.csv", rows)
    tables.write(run.DEST/"paired.csv", tables.effects(tags, columns, weights))
    print("verified modes", len(run.MODES), "options", len(names), "statistical contrasts", len(tags))


if __name__ == "__main__":
    study()
