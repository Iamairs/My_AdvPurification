"""Recompute paired tables, conditional intervals, and geometry without images or models."""

from cifar_refine_report import (
    DOC as PREVIOUS,
    MAIN,
    READERS,
    prediction,
    weights,
    exact_p,
    holm,
    metrics,
    aggregate,
    read,
    save,
    np,
)

DOC = PREVIOUS / "align"
CASES = ("dev", "oldfield", "audit", "audit_repeat")
JOINT = ("joint", "all3")


def estimate(values, w, eligible=None):
    """Ratio of two image-cluster totals. Missing projections never count as zero."""
    valid = np.isfinite(values)
    if eligible is not None:
        valid &= eligible
    if not valid.any():
        return None
    top = np.where(valid, values, 0.0).sum(0)
    count = valid.sum(0)
    den = np.einsum("ij,j->i", w, count)
    num = np.einsum("ij,j->i", w, top)
    draws = num[den > 0] / den[den > 0]
    low, high = np.quantile(draws, [0.025, 0.975])
    return int(count.sum()), float(top.sum() / count.sum()), float(low), float(high)


def contrasts(methods):
    for method in MAIN:
        for ref in (
            method,
            method + "_new",
            "anchor",
            "core",
            "single",
            "one_noise",
            "mean",
            "raw",
            *(
                method + "_" + k
                for k in ("low", "half", "raw", "bare_fix", "noise_fix", "shift", "old_fix", "mix")
            ),
        ):
            if ref in methods:
                yield method + "_fix", ref
        for ref in (method, method + "_noise", method + "_bare"):
            yield method + "_new", ref
        yield method + "_bare_fix", method + "_bare"
    for pair in (
        ("middle_fix", "adaptive_fix"),
        ("middle_fix", "variance_fix"),
        ("adaptive_fix", "variance_fix"),
        ("core", "anchor"),
        ("core_fix", "core"),
    ):
        yield pair


def compare(case, group, r, info, w, *, pairs=contrasts, primary_suffix=("_fix", "_new")):
    out = []
    for name, ref in pairs(info):
        a, b = info[name], info[ref]
        for k in (
            "ok",
            "spoilt",
            "joint",
            "all3",
            "rmse",
            "ssim",
            "edge_cos",
            "projection",
            "response",
            "margin",
        ):
            if k not in a or (group == "clean" and k in JOINT):
                continue
            if r != "resnet18" and k not in ("ok", "spoilt", *JOINT):
                continue
            d = a[k].astype(float) - b[k].astype(float)
            scale = 100 if k in ("ok", "spoilt", *JOINT) else 1
            keep = a["lost"] if k in JOINT else None
            result = estimate(scale * d, w, keep)
            if result is None:
                continue
            n, mean, lo, hi = result
            primary = (
                r == "resnet18"
                and group == "fixed"
                and k == "joint"
                and (name, ref) in {(m + primary_suffix[0], m + primary_suffix[1]) for m in MAIN}
            )
            out.append(
                dict(
                    case=case,
                    group=group,
                    reader=r,
                    method=name,
                    ref=ref,
                    metric=k,
                    n=n,
                    delta=mean,
                    lo=lo,
                    hi=hi,
                    gain=int((d > 0).sum()),
                    loss=int((d < 0).sum()),
                    permutation=exact_p(d.sum(0)) if primary else "",
                    holm="",
                )
            )
    primary = [v for v in out if v["permutation"] != ""]
    if r == "resnet18" and group == "fixed":
        assert len(primary) == 3
        for row, p in zip(primary, holm([v["permutation"] for v in primary]), strict=True):
            row["holm"] = f"{p:.10g}"
            row["permutation"] = f'{row["permutation"]:.10g}'
    return out


def consensus(case, rows, clean, methods, y):
    def ok(name, views):
        return np.logical_and.reduce([prediction(views[name], r) == y for r in READERS])

    before = ok("raw", clean)
    lost = np.stack([before & ~ok("raw", v) for v in rows])
    out = []
    for name in methods:
        after = np.stack([ok(name, v) for v in rows])
        closer = np.stack([np.asarray(v[name]["rmse"]) < v["raw"]["rmse"] for v in rows])
        out.append(
            dict(
                case=case,
                method=name,
                clean_total=len(y),
                initial=int(before.sum()),
                spoilt=int((before & ~ok(name, clean)).sum()),
                total=after.size,
                ok=int(after.sum()),
                lost=int(lost.sum()),
                recovered=int((after & lost).sum()),
                joint=int((after & lost & closer).sum()),
                both_total=len(y),
                all_attacks_correct=int(after.all(0).sum()),
            )
        )
    return out


def geometry(case, keys, pack, w, group):
    out = []
    first = pack[keys[0]]["diagnostic"]
    for label, record in first.items():
        for metric in record:
            a = np.asarray([pack[k]["diagnostic"][label][metric] for k in keys], float)
            result = estimate(a, w)
            if result is None:
                continue
            n, mu, lo, hi = result
            out.append(
                dict(
                    case=case,
                    group=group,
                    step=label,
                    metric=metric,
                    n=n,
                    mean=mu,
                    lo=lo,
                    hi=hi,
                    positive=int((a > 0).sum()),
                    negative=int((a < 0).sum()),
                )
            )
    return out


def bias(case, rows, clean):
    """E||F(a)-x||^2 = E||F(x)-x||^2 + E||F(a)-F(x)||^2 + interaction."""
    out = []
    for name in clean:
        before = np.asarray(clean[name]["rmse"], float) ** 2
        response = np.asarray([v[name]["response"] for v in rows]) ** 2
        total = np.asarray([v[name]["rmse"] for v in rows]) ** 2
        out.append(
            dict(
                case=case,
                method=name,
                n=total.size,
                mse=float(total.mean()),
                clean=float(before.mean()),
                response=float(response.mean()),
                interaction=float((total - before - response).mean()),
            )
        )
    return out


def summarize(case, info, pack, tables, **comparison):
    y = np.asarray(info["labels"])
    w = weights(y)
    clean = pack["clean"]["views"]
    for group, keys in (("clean", ["clean"]), ("fixed", info["routes"][1:])):
        rows = [pack[k]["views"] for k in keys]
        for r in READERS:
            methods = [name for name, v in clean.items() if r == "resnet18" or r in v["other"]]
            samples = {name: metrics(rows, r, name, y, clean) for name in methods}
            for n, m in samples.items():
                tables["overall"].append(aggregate(case, group, r, n, m))
                for i, key in enumerate(keys):
                    tables["detail"].append(aggregate(case, key, r, n, {k: a[i] for k, a in m.items()}))
            tables["paired"].extend(compare(case, group, r, samples, w, **comparison))
        tables["direction"].extend(geometry(case, keys, pack, w, group))
        if group == "fixed":
            common = [n for n, v in clean.items() if set(v["other"]) == set(READERS[1:])]
            tables["consensus"].extend(consensus(case, rows, clean, common, y))
            tables["bias"].extend(bias(case, rows, clean))


def offline(case, info, pack):
    import json
    import gzip

    extra = json.loads(gzip.decompress((DOC / f"{case}_offline.json.gz").read_bytes()))
    assert info["images"] == extra["images"] and info["field"] == extra["field"]
    keys = info["routes"][1:]
    assert list(extra["routes"]) == keys
    y = np.asarray(info["labels"])
    w = weights(y)
    rows = [dict(pack[key]["views"], **extra["routes"][key]) for key in keys]
    report = []
    for reader in READERS:
        for name in MAIN:
            variants = (
                "new",
                "fix",
                "bias",
                "response",
                "remove",
                "insert",
                "shift_remove",
                "shift_insert",
            )
            outputs = {tag: [v[name + "_" + tag] for v in rows] for tag in variants}
            ok = {
                tag: np.stack([prediction(row, reader) == y for row in items]).astype(float)
                for tag, items in outputs.items()
            }
            bias = 0.5 * ((ok["bias"] - ok["new"]) + (ok["fix"] - ok["response"]))
            response = 0.5 * ((ok["response"] - ok["new"]) + (ok["fix"] - ok["bias"]))
            np.testing.assert_array_equal(bias + response, ok["fix"] - ok["new"])
            for tag, d in dict(**ok, bias_effect=bias, response_effect=response).items():
                ref = "fix" if tag in ("remove", "shift_remove") else "new"
                if tag.endswith("_effect"):
                    diff = d
                    count = rmse = clip = ""
                    ref = ""
                else:
                    diff = d - ok[ref]
                    count = int(d.sum())
                    rmse = float(np.mean([v["rmse"] for v in outputs[tag]]))
                    clip = (
                        float(np.mean([v["clip_pct"] for v in outputs[tag]]))
                        if tag not in ("new", "fix")
                        else ""
                    )
                n, avg, lo, hi = estimate(100 * diff, w)
                report.append(
                    dict(
                        case=case,
                        reader=reader,
                        method=name,
                        control=tag,
                        ref=ref,
                        n=n,
                        correct=count,
                        delta=avg,
                        lo=lo,
                        hi=hi,
                        rmse=rmse,
                        clip_pct=clip,
                    )
                )
    return report


def run():
    tables = {k: [] for k in ("overall", "detail", "paired", "direction", "consensus", "bias", "offline")}
    for case in CASES:
        info, pack = read(DOC / f"{case}.json.gz")
        assert info["case"] == case and info["alignment"]["independent"]["field"] != info["field"]
        if case in ("dev", "audit"):
            primary = info
        else:
            assert all(
                info[k] == primary[k]
                for k in ("ids", "labels", "images", "network", "routes", "extra_readers", "inputs")
            )
            assert info["field"] != primary["field"]
            assert (
                info["alignment"]["independent"]["field"] != primary["alignment"]["independent"]["field"]
            )
        if case == "audit":
            earlier, _ = read(PREVIOUS / "new.json.gz")
            excluded = info["inputs"]["excluded"]
            assert len(excluded) == 1200 and set(earlier["ids"]) <= set(excluded)
        summarize(case, info, pack, tables)
        if case.startswith("audit"):
            tables["offline"].extend(offline(case, info, pack))
    for name, rows in tables.items():
        save("cifar_texture/refine/align/" + name, rows)


if __name__ == "__main__":
    run()
