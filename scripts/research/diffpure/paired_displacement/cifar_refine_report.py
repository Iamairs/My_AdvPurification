"""Rebuild tables from paired model predictions. NumPy only."""

from summarize import DOC as TOP, read, weights, interval, save, np

DOC = TOP / "cifar_texture/refine"
CASES = ("dev", "oldfield", "new", "resample", "unguided")
MAIN = ("variance", "adaptive", "middle")
BASE = ("variance", "adaptive", "middle", "single", "first", "anchor", "core")
READERS = ("resnet18", "mobilenetv2", "shufflenetv2")


def valid(a):
    keep = np.isfinite(a)
    return int(keep.sum()), float(a[keep].mean()) if keep.any() else ""


def exact_p(delta):
    """Two-sided permutation p under paired method exchange within each original image."""
    delta = np.asarray(delta)
    target = abs(int(delta.sum()))
    law = np.array([1.0])
    for step in np.abs(delta).astype(int):
        if not step:
            continue
        law = 0.5 * (np.pad(law, (2 * step, 0)) + np.pad(law, (0, 2 * step)))
    return min(float(law[np.abs(np.arange(len(law)) - len(law) // 2) >= target].sum()), 1.0)


def holm(values):
    order = np.argsort(values)
    rank = np.asarray(values)[order] * np.arange(len(order), 0, -1)
    return np.minimum(1, np.maximum.accumulate(rank))[np.argsort(order)]


def prediction(row, reader):
    return np.asarray(row["pred"] if reader == "resnet18" else row["other"][reader])


def metrics(rows, reader, name, y, clean):
    def array(key):
        return np.array([v[name][key] for v in rows], float)

    original = prediction(clean["raw"], reader) == y
    input_ok = np.stack([prediction(v["raw"], reader) == y for v in rows])
    ok = np.stack([prediction(v[name], reader) == y for v in rows])
    wrong = original & ~input_ok
    closer = array("rmse") < np.array([v["raw"]["rmse"] for v in rows])
    better = closer.copy()
    for k in ("ssim", "edge_cos"):
        better &= array(k) > np.array([v["raw"][k] for v in rows])
    out = dict(
        ok=ok,
        lost=wrong,
        recovered=wrong & ok,
        spoilt=input_ok & ~ok,
        closer=closer,
        joint=wrong & ok & closer,
        all3=wrong & ok & better,
    )
    for k in ("rmse", "ssim", "edge_cos", "projection", "response"):
        if k in rows[0][name]:
            out[k] = array(k)
    if reader == "resnet18":
        out.update(margin=array("margin"), margin_drop=np.array(clean[name]["margin"]) - array("margin"))
    return out


def aggregate(case, group, r, n, m):
    out = dict(
        case=case, group=group, reader=r, method=n, n=m["ok"].size, acc=100 * float(m["ok"].mean())
    )
    for k in ("ok", "lost", "recovered", "spoilt", "closer", "joint", "all3"):
        out[k] = int(m[k].sum())
    for k in ("rmse", "ssim", "edge_cos", "projection", "response", "margin", "margin_drop"):
        count, mean = valid(m[k]) if k in m else (0, "")
        out[k] = mean
        if k == "projection":
            out["projection_n"] = count
    return out


def compare(case, group, r, n, ref, m, b, w, paired):
    for metric in (
        "ok",
        "rmse",
        "ssim",
        "edge_cos",
        "joint",
        "all3",
        "spoilt",
        "projection",
        "margin_drop",
    ):
        if metric not in m or metric not in b:
            continue
        diff = m[metric].astype(float) - b[metric].astype(float)
        if not np.isfinite(diff).all():
            continue
        scale = 100 if metric in ("ok", "joint", "all3", "spoilt") else 1
        avg, lo, hi = interval(scale * diff.mean(0), w)
        primary = (
            group == "fixed" and r == "resnet18" and metric == "ok" and n == ref + "_new" and ref in MAIN
        )
        paired.append(
            dict(
                case=case,
                group=group,
                reader=r,
                method=n,
                ref=ref,
                metric=metric,
                delta=avg,
                lo=lo,
                hi=hi,
                gain=int((diff > 0).sum()),
                loss=int((diff < 0).sum()),
                n=diff.size,
                permutation=exact_p(diff.sum(0)) if primary else "",
                holm="",
            )
        )


def contrasts(keys):
    for method in MAIN:
        new = method + "_new"
        for name in sorted(keys):
            if name == new:
                continue
            if name in (
                *BASE,
                "mean",
                "first_stats",
                "simple",
                "raw",
                "variance_new",
                "adaptive_new",
                "middle_new",
            ) or name.startswith(method + "_"):
                yield new, name
    for a, b in [
        ("core", "anchor"),
        ("core", "simple"),
        ("adaptive_base", "core"),
        ("middle_base", "core"),
        ("middle_flat", "middle"),
        ("middle_direct", "middle"),
        ("adaptive_swap", "adaptive"),
        ("first", "middle"),
        ("variance_half", "variance"),
        ("adaptive_one", "variance_new"),
    ]:
        if a in keys and b in keys:
            yield a, b


def summarize(case, info, pack, overall, detail, paired, diag):
    y = np.array(info["labels"])
    w = weights(y)
    clean = pack["clean"]["views"]
    routes = info["routes"][1:]
    for r in READERS:
        methods = [n for n, row in clean.items() if r == "resnet18" or r in row["other"]]
        for group, keys in (("clean", ["clean"]), ("fixed", routes)):
            rows = [pack[k]["views"] for k in keys]
            info_map = {name: metrics(rows, r, name, y, clean) for name in methods}
            for n, m in info_map.items():
                overall.append(aggregate(case, group, r, n, m))
                for i, key in enumerate(keys):
                    detail.append(aggregate(case, key, r, n, {k: a[i] for k, a in m.items()}))
            for n, ref in contrasts(methods):
                compare(case, group, r, n, ref, info_map[n], info_map[ref], w, paired)
    primary = [v for v in paired if v["case"] == case and v["permutation"] != ""]
    assert len(primary) == 3
    for v, p in zip(primary, holm([v["permutation"] for v in primary]), strict=True):
        v["holm"] = f"{p:.10g}"
        v["permutation"] = f'{v["permutation"]:.10g}'
    for group, keys in (("clean", ["clean"]), ("fixed", routes)):
        for k in pack["clean"]["diagnostic"]:
            a = np.array([pack[s]["diagnostic"][k] for s in keys], float)
            n, mean = valid(a)
            if not n:
                continue
            # The numerator and the number of valid measurements travel together.
            boot = np.einsum("ij,j->i", w, np.nansum(a, axis=0)) / np.einsum(
                "ij,j->i", w, np.isfinite(a).sum(0)
            )
            lo, hi = np.quantile(boot, [0.025, 0.975])
            diag.append(
                dict(case=case, group=group, metric=k, valid=n, mean=mean, lo=float(lo), hi=float(hi))
            )


def run():
    overall, detail, paired, diag = [], [], [], []
    for case in CASES:
        info, pack = read(DOC / f"{case}.json.gz")
        if case == "new":
            primary = info
        if case in ("resample", "unguided"):
            assert all(
                info[k] == primary[k]
                for k in ("ids", "labels", "images", "network", "routes", "extra_readers")
            )
            assert (case == "resample") == (info["field"] != primary["field"])
        summarize(case, info, pack, overall, detail, paired, diag)
    for name, rows in [("overall", overall), ("detail", detail), ("paired", paired), ("mechanism", diag)]:
        save("cifar_texture/refine/" + name, rows)


if __name__ == "__main__":
    run()
