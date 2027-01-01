"""Recompute paired summaries from the two small archives using NumPy."""

from summarize import read, save, interval, weights, DOC, np


def aggregate(path, detail, overall, paired):
    info, pack = read(path)
    y = np.array(info["labels"])
    w = weights(y)
    clean = pack["clean"]["views"]
    seed = info["seed"]
    keys = info["routes"][1:]
    by = {}
    for route, value in pack.items():
        rows = value["views"]
        for name, val in rows.items():
            for reader, pred in val["pred"].items():
                ok = np.array(pred) == y
                before = np.array(rows["raw"]["pred"][reader]) == y
                original = np.array(clean["raw"]["pred"][reader]) == y
                guided = np.array(rows["wide"]["pred"][reader]) == y
                lost = original & ~before
                better = np.array(val["rmse"]) < rows["raw"]["rmse"]
                metrics = dict(
                    acc=ok.astype(float) * 100,
                    original=original,
                    wrong=lost,
                    recovered=ok & lost,
                    joint=ok & lost & better,
                    spoilt=before & ~ok,
                    closer=better,
                    gain_vs_wide=~guided & ok,
                    loss_vs_wide=guided & ~ok,
                )
                metrics.update({k: np.array(v) for k, v in val.items() if k != "pred"})
                by[route, name, reader] = metrics
                detail.append(
                    dict(
                        seed=seed,
                        route=route,
                        reader=reader,
                        method=name,
                        n=len(y),
                        correct=int(ok.sum()),
                        **{
                            k: float(v.mean()) if k not in COUNTS else int(v.sum())
                            for k, v in metrics.items()
                        },
                    )
                )
    groups = {"clean": [("clean", r) for r in info["inputs"]["readers"]]}
    for prefix, routes in (("main", keys[:6]), ("extra", keys[6:])):
        if not routes:
            continue
        groups[prefix] = [(k, k.split("/")[0]) for k in routes]
        groups[prefix + "_other"] = [
            (k, r) for k in routes for r in info["inputs"]["readers"] if k.split("/")[0] != r
        ]
    for group, items in groups.items():
        values = {}
        for name in clean:
            rows = [by[k, name, r] for k, r in items]
            avg = {m: np.stack([v[m] for v in rows]).mean(0) for m in rows[0]}
            values[name] = avg
            n = len(items) * len(y)
            overall.append(
                dict(
                    seed=seed,
                    group=group,
                    method=name,
                    n=n,
                    correct=round(avg["acc"].mean() * n / 100),
                    **{
                        k: float(v.mean()) if k not in COUNTS else round(v.sum() * len(items))
                        for k, v in avg.items()
                    },
                )
            )
        for ref in clean:
            if ref == "min40":
                continue
            for metric in ("acc", "rmse", "ssim", "edge_cos", "bright_iou", "d2", "r2", "top", "rest"):
                delta = values["min40"][metric] - values[ref][metric]
                mean, lo, hi = interval(delta, w)
                paired.append(
                    dict(seed=seed, group=group, ref=ref, metric=metric, delta=mean, lo=lo, hi=hi)
                )


COUNTS = ("original", "wrong", "recovered", "joint", "spoilt", "closer", "gain_vs_wide", "loss_vs_wide")

if __name__ == "__main__":
    detail, overall, paired = [], [], []
    for seed in (155010, 165010):
        aggregate(DOC / "drift" / f"{seed}.json.gz", detail, overall, paired)
    for name, rows in [("detail", detail), ("overall", overall), ("paired", paired)]:
        save("drift/" + name, rows)
