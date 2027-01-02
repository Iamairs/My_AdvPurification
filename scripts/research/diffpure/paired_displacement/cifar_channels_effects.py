"""Report within-image layer swaps and image-only controls. NumPy only."""

from itertools import permutations
import gzip
import json

from cifar_channels_report import DOC, read, weights, save, np, MAIN, align


def decompose(values):
    """Average marginal change over the six orders of moment and pattern replacement."""
    result = {}
    for i, label in enumerate(("mean", "spread", "pattern")):
        changes = []
        for order in permutations(range(3)):
            start = ["0"] * 3
            for j in order[: order.index(i)]:
                start[j] = "1"
            before = values["".join(start)]
            start[i] = "1"
            changes.append(values["".join(start)] - before)
        result[label] = np.mean(changes, 0)
    total = values["111"] - values["000"]
    np.testing.assert_allclose(sum(result.values()), total, atol=1.0e-10)
    moment = 0.5 * (values["110"] - values["000"] + values["111"] - values["001"])
    return dict(result, combined=moment, shape=total - moment, total=total)


def merge(case, group, name, rows, y, w, summary, diffs):
    data = {}
    for key in rows[0]:

        def get(f):
            return np.array([r[key][f] for r in rows], float)

        vals = {k: get(k) for k in ("relative", "spread", "pooled", "deep", "margin", "negative", "flat")}
        acc = 100.0 * (get("pred") == y)
        data[key] = dict(ok=acc, **vals)
        out = dict(
            case=case,
            group=group,
            method=name,
            key=key,
            n=acc.size,
            ok=int((acc > 0).sum()),
            mobile="",
            shuffle="",
            rmse="",
            step="",
            **{k: float(v.mean()) for k, v in vals.items()},
        )
        if "other" in rows[0][key]:
            for alias, network in [("mobile", "mobilenetv2"), ("shuffle", "shufflenetv2")]:
                observed = np.array([r[key]["other"][network] for r in rows])
                out[alias] = int((observed == y).sum())
            for metric in ("rmse", "step"):
                out[metric] = float(get(metric).mean())
                data[key][metric] = get(metric)
        summary.append(out)
    for metric in ("ok", "deep", "relative", "spread", "pooled", "margin", "rmse"):
        values = {k: v[metric] for k, v in data.items() if metric in v}

        def paired(tag, a):
            n, avg, lo, hi = align.estimate(a, w)
            diffs.append(
                dict(
                    case=case,
                    group=group,
                    method=name,
                    effect=tag,
                    metric=metric,
                    n=n,
                    delta=avg,
                    lo=lo,
                    hi=hi,
                    positive=int((a > 0).sum()),
                    negative=int((a < 0).sum()),
                )
            )

        if metric in ("ok", "deep", "margin"):
            for label, arr in decompose(values).items():
                paired(label, arr)
        for tag in (
            "110",
            "001",
            "100",
            "010",
            "nonnegative_110",
            "nonnegative_001",
            "scale",
            "undo_scale",
            "permuted",
            "reverse",
            "shift",
            "white",
            "achromatic",
            "chromatic",
            "111",
        ):
            if tag in values:
                paired(tag + "-000", values[tag] - values["000"])
                if tag in (
                    "white",
                    "shift",
                    "reverse",
                    "achromatic",
                    "chromatic",
                    "110",
                    "001",
                    "nonnegative_110",
                    "scale",
                ):
                    paired("111-" + tag, values["111"] - values[tag])


def run():
    summary, diffs = [], []
    for case in ("colour", "colour_repeat"):
        raw = json.loads(gzip.decompress((DOC / f"{case}_swap.json.gz").read_bytes()))
        info, pack = read(DOC / f"{case}.json.gz")
        assert raw["images"] == info["images"] and raw["field"] == info["field"]
        assert raw["independent"]["field"] != info["field"]
        y = np.array(info["labels"])
        w = weights(y)
        for group, keys in (("clean", ["clean"]), ("fixed", info["routes"][1:])):
            for name in MAIN:
                rows = [raw["results"][key][name] for key in keys]
                for key, row in zip(keys, rows, strict=True):
                    for tag, suffix in (("000", "_bare"), ("111", "_new")):
                        assert row[tag]["pred"] == pack[key]["views"][name + suffix]["pred"]
                merge(case, group, name, rows, y, w, summary, diffs)
    save("cifar_texture/refine/channels/interventions", summary)
    save("cifar_texture/refine/channels/contributions", diffs)


if __name__ == "__main__":
    run()
