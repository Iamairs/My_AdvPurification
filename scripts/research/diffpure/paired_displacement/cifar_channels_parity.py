"""Numerical checks and paired estimates for the sign-response diagnostics. NumPy only."""

import gzip
import json
from cifar_channels_report import DOC, read, save, np, MAIN, align, weights


def summarize(case):
    info, pack = read(DOC / f"{case}.json.gz")
    raw = json.loads(gzip.decompress((DOC / f"{case}_gate.json.gz").read_bytes()))
    assert info["images"] == raw["images"] and info["field"] == raw["field"]
    assert list(raw["results"]) == info["routes"]
    labels = np.array(info["labels"])
    w = weights(labels)
    result = []
    for group, routes in (("fixed", info["routes"][1:]), ("clean", ["clean"])):
        for name in MAIN:
            obs = [raw["results"][key][name] for key in routes]

            def record(stage, metric, values, ref=""):
                n, mean, lo, hi = align.estimate(values, w)
                result.append(
                    dict(
                        case=case,
                        group=group,
                        method=name,
                        stage=stage,
                        metric=metric,
                        ref=ref,
                        n=n,
                        mean=mean,
                        lo=lo,
                        hi=hi,
                        maximum=float(values.max()),
                        positive=int((values > 0).sum()),
                        negative=int((values < 0).sum()),
                    )
                )

            for key, source in zip(routes, obs, strict=True):
                for tag, suffix in (("bare", "_bare"), ("positive", "_new")):
                    assert source["views"][tag]["pred"] == pack[key]["views"][name + suffix]["pred"]
            for key in obs[0]["checks"]:
                values = np.array([v["checks"][key] for v in obs])
                record("input", key, values)
                if key == "pre_gap":
                    assert values.max() < 1.0e-5
                if key == "relu_gap":
                    assert values.max() < 1.0e-6
            for stage, metrics in obs[0]["parts"].items():
                for metric in metrics:
                    values = np.array([v["parts"][stage][metric] for v in obs])
                    if metric.endswith("share"):
                        assert np.all((values >= 0) & (values <= 1))
                    record(stage, metric, values)
            scans = {}
            for key in obs[0]["views"]:

                def get(metric):
                    return np.asarray([o["views"][key][metric] for o in obs])

                scans[key] = {
                    "acc": 100.0 * (get("pred") == labels),
                    "deep": get("deep"),
                    "margin": get("margin"),
                }
            for key in ("rect", "block"):
                for suffix in ("odd", "positive_odd"):
                    tag = key + "_" + suffix
                    scans[tag] = {
                        k: 0.5 * (v + scans[tag + "_n"][k]) for k, v in scans[tag + "_p"].items()
                    }
            scans["both"] = {k: 0.5 * (v + scans["negative"][k]) for k, v in scans["positive"].items()}
            for tag, values in scans.items():
                for metric, a in values.items():
                    record(tag, metric, a)
                    for ref in ("center", "both"):
                        if tag != ref:
                            record(tag, metric, a - scans[ref][metric], ref)
    return result


if __name__ == "__main__":
    rows = []
    for case in ("colour", "colour_repeat"):
        rows.extend(summarize(case))
    save("cifar_texture/refine/channels/parity", rows)
