"""Recreate per-condition summaries and stratified paired intervals with NumPy."""

from summarize import DOC, read, weights, interval, save, np

ROOT = DOC / "cifar_texture/transfer"
CASES = ("dev", "hold", "repeat", "plain")
COUNTS = ("correct", "lost", "recovered", "spoilt", "joint", "joint_all", "closer", "gains", "losses")


def summary(case, route, method, metrics, n, kind):
    return dict(
        case=case,
        route=route,
        method=method,
        kind=kind,
        n=n,
        **{k: round(float(v.mean()) * n) if k in COUNTS else float(v.mean()) for k, v in metrics.items()},
    )


def score(case, info, pack, detail, overall):
    y = np.array(info["labels"])
    clean = pack["clean"]["views"]
    original = np.array(clean["raw"]["pred"]) == y
    by = {}
    for key, item in pack.items():
        raw = item["views"]["raw"]
        before = np.array(raw["pred"]) == y
        baseline = np.array(item["views"]["t20"]["pred"]) == y
        lost = original & ~before
        for kind in ("views", "oracle"):
            for name, row in item[kind].items():
                ok = np.array(row["pred"]) == y
                v = {
                    k: np.array(row[k], float)
                    for k in ("rmse", "ssim", "edge_cos", "margin", "local_std")
                }
                v["response"] = np.array(row.get("response", [np.nan] * len(y)), float)
                v["projection"] = np.array(row.get("projection", [np.nan] * len(y)), float)
                v["clipped"] = np.array(row.get("clipped", [np.nan] * len(y)), float)
                if name in clean:
                    v["margin_drop"] = np.array(clean[name]["margin"]) - v["margin"]
                else:
                    v["margin_drop"] = np.full(len(y), np.nan)
                closer = v["rmse"] < raw["rmse"]
                joint = lost & ok & closer
                v.update(
                    acc=100.0 * ok,
                    correct=ok,
                    lost=lost,
                    recovered=lost & ok,
                    spoilt=before & ~ok,
                    closer=closer,
                    joint=joint,
                    joint_all=joint & (v["ssim"] > raw["ssim"]) & (v["edge_cos"] > raw["edge_cos"]),
                    gains=ok & ~baseline,
                    losses=baseline & ~ok,
                )
                by[key, name] = v
                detail.append(summary(case, key, name, v, len(y), kind))
    results = {}
    for kind in ("views", "oracle"):
        for name in pack[info["routes"][1]][kind]:
            rows = [by[k, name] for k in info["routes"][1:]]
            summed = {k: np.stack([r[k] for r in rows]).mean(axis=0) for k in rows[0]}
            if name in clean:
                results["clean", name] = by["clean", name]
                overall.append(summary(case, "clean", name, by["clean", name], len(y), kind))
            results["fixed", name] = summed
            overall.append(summary(case, "fixed", name, summed, len(y) * len(rows), kind))
    return results


def run():
    overall, detail, paired = [], [], []
    all_results = {}
    for case in CASES:
        info, pack = read(ROOT / f"{case}.json.gz")
        if case == "hold":
            primary = info
        if case in ("plain", "repeat"):
            for key in ("ids", "labels", "images", "network", "routes"):
                assert info[key] == primary[key]
            assert (case == "repeat") == (info["field"] != primary["field"])
        results = score(case, info, pack, detail, overall)
        all_results[case] = results
        w = weights(np.array(info["labels"]))
        contrasts = [
            ("t1", r)
            for r in (
                "t20",
                "t5",
                "t10",
                "single",
                "tex1_stat1",
                "tex1_early_mean",
                "tex1_early_var",
                "high3",
                "low3",
                "matched_low",
                "moved_high",
                "reverse_high",
                "base1_response20",
                "base20_response1",
            )
        ]
        contrasts.extend(
            [
                ("t20", "tex20_stat1"),
                ("t10", "tex10_stat10"),
                ("candidate", "t1"),
                ("candidate", "t10"),
                ("candidate", "single"),
                ("high3", "low3"),
                ("high3", "matched_low"),
                ("high3", "moved_high"),
                ("high3", "reverse_high"),
                ("base1_response20", "t20"),
                ("base20_response1", "t20"),
                ("clean_tex1", "clean_tex20"),
                ("clean_stats1", "clean_stats20"),
            ]
        )
        for method, baseline, control in [("late_reduce", "t20", "late"), ("early_add", "t1", "early")]:
            for ref in (baseline, control + "_shift", control + "_scale"):
                contrasts.append((method, ref))

        def compare(group, a, b, other, refcase):
            if (group, a) not in results or (group, b) not in other:
                return
            for metric in (
                "acc",
                "rmse",
                "ssim",
                "edge_cos",
                "margin",
                "response",
                "projection",
                "margin_drop",
            ):
                d = results[group, a][metric] - other[group, b][metric]
                if not np.isfinite(d).all():
                    continue
                avg, lo, hi = interval(d, w)
                paired.append(
                    dict(
                        case=case,
                        group=group,
                        method=a,
                        ref_case=refcase,
                        ref=b,
                        metric=metric,
                        delta=avg,
                        lo=lo,
                        hi=hi,
                    )
                )

        for group in ("clean", "fixed"):
            for a, b in contrasts:
                compare(group, a, b, results, case)
            if case == "plain":
                for a in ("t1", "t10", "t20", "candidate", "single"):
                    compare(group, a, a, all_results["hold"], "hold")
        cells = {
            name: results["fixed", name]["acc"]
            for name in ("t1", "t20", "base1_response20", "base20_response1")
        }
        for source, sign in [("base", 1), ("response", -1)]:
            d = (
                cells["t1"]
                - cells["t20"]
                + sign * (cells["base1_response20"] - cells["base20_response1"])
            ) / 2
            avg, lo, hi = interval(d, w)
            paired.append(
                dict(
                    case=case,
                    group="fixed",
                    method=source,
                    ref_case=case,
                    ref="two_orders",
                    metric="contribution_pp",
                    delta=avg,
                    lo=lo,
                    hi=hi,
                )
            )
    for name, rows in [("overall", overall), ("detail", detail), ("paired", paired)]:
        for row in rows:
            for k, v in row.items():
                if isinstance(v, float) and not np.isfinite(v):
                    row[k] = ""
        save("cifar_texture/transfer/" + name, rows)


if __name__ == "__main__":
    run()
