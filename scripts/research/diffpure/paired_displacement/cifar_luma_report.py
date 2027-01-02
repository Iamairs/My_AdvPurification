"""Rebuild the post-hoc luma controls. No model or image access."""

from cifar_luma_archive import read_scores
from cifar_channels_report import DOC as PREVIOUS, MAIN, read, align, weights, save, np

DOC = PREVIOUS / "luma"


def pairs(names):
    for k in MAIN:
        main = k + "_luma"
        for name in names:
            if name == main:
                continue
            if name in ("anchor", "core", "raw", "single", "mean", k) or name.startswith(k + "_"):
                yield main, name
        for tag in ("project", "real", "plain", "half", "colour", "white", "along", "mix", "no_fit"):
            if k + "_" + tag in names:
                yield k + "_" + tag, k + "_base"
        for target in ("_plain", "_split"):
            yield k + "_base", k + target
        for tag in (
            "base",
            "plain",
            "luma",
            "split",
            "real",
            "half",
            "edge_half",
            "blend_shift",
            "blend_flipped",
            "blend_self",
            "blend_fit",
            "blend_anchor",
            "blend_noise",
            "plain_edge",
            "plain_sharp",
            "base_sharp",
            "anchor_sharp",
        ):
            yield k + "_blend", k + "_" + tag
        for tag in ("edge", "sharp"):
            yield k + "_plain_" + tag, k + "_plain"


def features(case, info, pack):
    out = []
    w = weights(np.asarray(info["labels"]))
    for group, keys in (("clean", ["clean"]), ("fixed", info["routes"][1:])):
        data = pack["clean"]["features"]
        for name in data:
            method = name.split("_")[0]
            for metric in ("early_pooled", "early_relative", "early_spread", "late_pooled"):

                def read_values(key):
                    return np.array([pack[s]["features"][key][metric] for s in keys], float)

                values = read_values(name)
                for ref in ("", method + "_base", method + "_plain"):
                    if ref == name:
                        continue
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
        k: [] for k in ("overall", "detail", "paired", "direction", "consensus", "bias", "features")
    }
    for case in ("colour", "colour_repeat", "dev", "oldfield"):
        info, pack = read_scores(DOC / f"{case}.npz")
        old, prior = read(PREVIOUS / f"{case}.json.gz")
        assert all(old[k] == v for k, v in info.items() if k != "luma")
        assert info["luma"]["independent"]["field"] != info["field"]
        for key in info["routes"]:
            for name in prior[key]["views"]:
                if name in ("raw", "anchor", "core", "single", "mean", *MAIN) or name in {
                    m + s for m in MAIN for s in ("_plain", "_new", "_fix", "_split")
                }:
                    assert name not in pack[key]["views"]
                    pack[key]["views"][name] = prior[key]["views"][name]
            for k in MAIN:
                tag = k + "_plain"
                pool = pack[key]["features"][tag]["late_pooled"]
                np.testing.assert_allclose(
                    pool, prior[key]["features"][tag]["late_pooled"], rtol=0.0, atol=2.0e-6
                )
        align.summarize(case, info, pack, tables, pairs=pairs, primary_suffix=("_luma", "_plain"))
        tables["features"].extend(features(case, info, pack))
    for name, rows in tables.items():
        save("cifar_texture/refine/channels/luma/" + name, rows)


if __name__ == "__main__":
    run()
