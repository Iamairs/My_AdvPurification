"""Rebuild paired and frequency analyses from per-image observations only."""

import cifar_align_report as align
from cifar_refine_report import MAIN, DOC as PREVIOUS, weights, read, save, np

DOC = PREVIOUS / "channels"
CASES = ("dev", "oldfield", "colour", "colour_repeat")


def comparisons(methods):
    for method in MAIN:
        final = method + "_split"
        for name in methods:
            if name == final:
                continue
            if name in (method, "anchor", "core", "single", "mean", "raw") or name.startswith(
                method + "_"
            ):
                yield final, name
        yield method + "_fix", method + "_new"
        yield method + "_new", method
        yield method + "_fix", method
        if method + "_light" in methods:
            for tag in ("light", "colour", "uncorrected", "grey", "linear", "shifted"):
                yield method + "_" + tag, method + "_fix"
    for pair in (
        ("middle_split", "adaptive_split"),
        ("middle_split", "variance_split"),
        ("adaptive_split", "variance_split"),
        ("core", "anchor"),
    ):
        yield pair


def bands(case, info, pack):
    routes = info["routes"][1:]

    def measure(name, k):
        return np.asarray([pack[key]["bands"][name][k] for key in routes], float)

    denom = measure("raw", "total")
    con = []
    diff = []
    w = weights(np.asarray(info["labels"]))
    for name in pack[routes[0]]["bands"]:
        values = {k: measure(name, k) for k in ("total", "response", "clean", "dot")}
        baseline = name.removesuffix("_split") + "_fix" if name.endswith("_split") else None
        total = values["total"]
        # Parseval, plus the same-field denominator for the signed projection.
        norm = np.asarray([pack[r]["views"][name]["rmse"] for r in routes])
        np.testing.assert_allclose(total.sum((2, 3)), norm**2, atol=0.0002, rtol=0.00003)
        for i, col in enumerate(("intensity", "colour", "all")):
            for j, freq in enumerate(("low", "middle", "high", "all")):

                def take(v):
                    sub = v if i == 2 else v[:, :, i : i + 1]
                    sub = sub if j == 3 else sub[:, :, :, j : j + 1]
                    return sub.sum((2, 3))

                den = take(denom)
                data = {k: float(take(v).mean()) for k, v in values.items()}
                data["interaction"] = data["total"] - data["response"] - data["clean"]
                valid = den > 1.0e-10
                n = int(valid.sum())
                data["input"] = float(den.mean())
                data["proj"] = float(take(values["dot"])[valid].sum() / den[valid].sum()) if n else ""
                data["proj_n"] = n
                con.append(dict(case=case, method=name, channel=col, band=freq, n=den.size, **data))
                if baseline and i != 2 and j != 3:
                    for metric in ("total", "clean", "response", "dot"):
                        change = take(values[metric] - measure(baseline, metric))
                        count, avg, lo, hi = align.estimate(change, w)
                        diff.append(
                            dict(
                                case=case,
                                method=name,
                                ref=baseline,
                                channel=col,
                                band=freq,
                                metric=metric,
                                n=count,
                                delta=avg,
                                lo=lo,
                                hi=hi,
                                lower=int((change < 0).sum()),
                            )
                        )
    return con, diff


def features(case, info, pack):
    out = []
    w = weights(np.asarray(info["labels"]))
    for group, keys in (("clean", ["clean"]), ("fixed", info["routes"][1:])):
        data = pack["clean"]["features"]
        for name in data:
            for metric in data[name]:

                def read_values(key):
                    return np.array([pack[s]["features"][key][metric] for s in keys], float)

                values = read_values(name)
                for ref in [""] + [
                    method + b
                    for method in MAIN
                    for a, b in (
                        ("_new", "_bare"),
                        ("_fix", "_bare_fix"),
                        ("_split", "_no_texture"),
                        ("_fix", "_new"),
                        ("_split", "_fix"),
                        ("_split", "_plain"),
                    )
                    if name == method + a
                ]:
                    v = values - read_values(ref) if ref else values
                    n, avg, lo, hi = align.estimate(v, w)
                    out.append(
                        dict(
                            case=case,
                            group=group,
                            method=name,
                            ref=ref,
                            metric=metric,
                            n=n,
                            mean=avg,
                            lo=lo,
                            hi=hi,
                            positive=int((v > 0).sum()),
                            negative=int((v < 0).sum()),
                        )
                    )
    return out


def run():
    tables = {
        k: []
        for k in (
            "overall",
            "detail",
            "paired",
            "direction",
            "consensus",
            "bias",
            "bands",
            "changes",
            "features",
        )
    }
    for case in CASES:
        info, pack = read(DOC / f"{case}.json.gz")
        if case in ("dev", "colour"):
            primary = info
        else:
            assert all(
                info[k] == primary[k]
                for k in (
                    "ids",
                    "labels",
                    "images",
                    "network",
                    "routes",
                    "extra_readers",
                    "inputs",
                    "channels",
                )
            )
            assert info["field"] != primary["field"]
        if case == "colour":
            earlier, _ = read(align.DOC / "audit.json.gz")
            excluded = info["inputs"]["excluded"]
            assert len(excluded) == 1400 and set(earlier["ids"]) <= set(excluded)
        align.summarize(case, info, pack, tables, pairs=comparisons, primary_suffix=("_split", "_fix"))
        results, changes = bands(case, info, pack)
        tables["bands"].extend(results)
        tables["changes"].extend(changes)
        tables["features"].extend(features(case, info, pack))
    for name, rows in tables.items():
        save("cifar_texture/refine/channels/" + name, rows)


if __name__ == "__main__":
    run()
