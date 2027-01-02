"""Compare aligned main and repeat fields separately using archived image-level scores."""

from cifar_luma_archive import read_scores
from cifar_luma_report import DOC as PREVIOUS, MAIN, align, weights, save, np, read

DOC = PREVIOUS / "stability"
FOLDERS = {1: PREVIOUS.parent.parent, 2: PREVIOUS.parent.parent / "align", 3: PREVIOUS.parent}
CASES = dict(new=1, resample=1, audit=2, audit_repeat=2, colour=3, colour_repeat=3)


def pairs(names):
    for k in MAIN:
        yield k + "_own", k + "_plain"
        for other in (
            k + "_plain",
            k + "_own",
            k + "_moved",
            k + "_new",
            k + "_fix",
            "mean_sharp",
            "anchor_sharp",
        ):
            yield k + "_plain_sharp", other
    yield "mean_sharp", "mean"
    yield "anchor_sharp", "anchor"


def run():
    tables = {k: [] for k in ("overall", "detail", "paired", "consensus")}
    seen = set()
    for case, idx in CASES.items():
        info, pack = read_scores(DOC / f"{case}.npz")
        original, old = read(FOLDERS[idx] / f"{case}.json.gz")
        assert (
            info["case"] == case
            and info["images"] == original["images"]
            and info["field"] == original["field"]
        )
        assert info["sharpen"]["rms"] == 1 / 255
        if case in ("new", "audit", "colour"):
            assert seen.isdisjoint(info["ids"])
            seen.update(info["ids"])
            first = info
        else:
            assert info["field"] != first["field"]
            assert all(
                info[k] == first[k] for k in ("ids", "labels", "images", "network", "extra_readers")
            )
        for key in info["routes"]:
            for name in [k + "_new" for k in MAIN] + ["raw", "mean", "anchor"]:
                assert pack[key]["views"][name]["pred"] == old[key]["views"][name]["pred"]
        labels = np.array(info["labels"])
        w = weights(labels)
        clean = pack["clean"]["views"]
        for group, keys in (("clean", ["clean"]), ("fixed", info["routes"][1:])):
            rows = [pack[key]["views"] for key in keys]
            for reader in align.READERS:
                data = {name: align.metrics(rows, reader, name, labels, clean) for name in clean}
                for name, metrics in data.items():
                    tables["overall"].append(align.aggregate(case, group, reader, name, metrics))
                    for i, key in enumerate(keys):
                        tables["detail"].append(
                            align.aggregate(
                                case, key, reader, name, {k: a[i] for k, a in metrics.items()}
                            )
                        )
                tables["paired"].extend(
                    align.compare(
                        case,
                        group,
                        reader,
                        data,
                        w,
                        pairs=pairs,
                        primary_suffix=("_plain_sharp", "_plain"),
                    )
                )
            if group == "fixed":
                tables["consensus"].extend(align.consensus(case, rows, clean, clean, labels))
    assert len(seen) == 600
    for name, rows in tables.items():
        save("cifar_texture/refine/channels/luma/stability/" + name, rows)


if __name__ == "__main__":
    run()
