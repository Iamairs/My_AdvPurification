"""Reproduce the paired tables using only the per-image archives and NumPy."""

from summarize import DOC, np, read, weights, interval, save

CASES = ("main", "repeat", "plain", "level120", "level70")
COUNT = {"correct", "lost", "recovered", "spoilt", "closer", "joint", "joint_all", "gains", "losses"}


def aggregate(case, info, pack, detail, overall):
    y = np.array(info["labels"])
    clean = pack["clean"]["views"]
    original = np.array(clean["raw"]["pred"]) == y
    by = {}
    for route, item in pack.items():
        raw = item["views"]["raw"]
        before = np.array(raw["pred"]) == y
        single = np.array(item["views"]["single"]["pred"]) == y
        lost = original & ~before
        for method, row in item["views"].items():
            ok = np.array(row["pred"]) == y
            v = {k: np.array(a) for k, a in row.items() if k != "pred"}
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
                gains=ok & ~single,
                losses=single & ~ok,
            )
            by[route, method] = v
            detail.append(summary(case, method, route, v, len(y)))
    result = {}
    for method in clean:
        rows = [by[k, method] for k in info["routes"][1:]]
        for group, metrics in (
            ("clean", by["clean", method]),
            ("attacked", {k: np.stack([r[k] for r in rows]).mean(0) for k in rows[0]}),
        ):
            result[group, method] = metrics
            overall.append(
                summary(case, method, group, metrics, len(y) * (1 if group == "clean" else len(rows)))
            )
    return result


def summary(case, method, group, metrics, n):
    return dict(
        case=case,
        group=group,
        method=method,
        n=n,
        **{k: round(float(v.mean()) * n) if k in COUNT else float(v.mean()) for k, v in metrics.items()},
    )


def run():
    detail, overall, paired = [], [], []
    results = {}
    base = None
    for case in CASES:
        info, pack = read(DOC / "cifar_texture" / f"{case}.json.gz")
        if base is None:
            base = info
        for key in ("ids", "labels", "images", "network", "routes"):
            assert info[key] == base[key]
        assert info["case"] == case and (info["field"] == base["field"]) == (case != "repeat")
        results[case] = aggregate(case, info, pack, detail, overall)
    w = weights(np.array(base["labels"]))
    for case, rows in results.items():
        for group in ("clean", "attacked"):
            for name in ("variance", "adaptive", "middle", "single", "mean"):
                refs = [
                    (case, r) for r in ("single", "mean", "adaptive", "variance", "middle") if r != name
                ]
                if case == "main":
                    refs.append(("plain", name))
                for ref_case, ref in refs:
                    for metric in ("acc", "rmse", "ssim", "edge_cos", "local_std", "response"):
                        delta = rows[group, name][metric] - results[ref_case][group, ref][metric]
                        avg, lo, hi = interval(delta, w)
                        paired.append(
                            dict(
                                case=case,
                                group=group,
                                method=name,
                                ref_case=ref_case,
                                ref=ref,
                                metric=metric,
                                delta=avg,
                                lo=lo,
                                hi=hi,
                            )
                        )
    for key, rows in (("detail", detail), ("overall", overall), ("paired", paired)):
        save("cifar_texture/" + key, rows)


if __name__ == "__main__":
    run()
