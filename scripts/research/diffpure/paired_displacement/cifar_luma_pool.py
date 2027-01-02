"""Describe the three reused batches. Resample images inside each cohort and class."""

from cifar_luma_stability import DOC, read_scores, MAIN, align, save, np, CASES, FOLDERS, read


def stratum_weights(labels, groups, repetitions=5000):
    """Keep both losses and the same random field together for an image."""
    rng = np.random.default_rng(20270102)
    if len(labels) != len(groups):
        raise ValueError("Missing groups")
    out = np.zeros((repetitions, len(labels)), float)
    for group in np.unique(groups):
        for label in np.unique(labels):
            ids = np.flatnonzero((groups == group) & (labels == label))
            n = len(ids)
            if not n:
                raise ValueError("Empty stratum")
            out[:, ids] = rng.multinomial(n, [1 / n] * n, size=repetitions)
    return out / len(labels)


def merge_cases(keys):
    ids = set()
    cohorts = []
    labels = []
    data = []
    for key in keys:
        meta, pack = read_scores(DOC / f"{key}.npz")
        assert meta["routes"] == ["clean", "pgd_ce_exact", "pgd_margin_exact"]
        previous, source = read(FOLDERS[CASES[key]] / f"{key}.json.gz")
        assert all(
            meta[k] == previous[k]
            for k in ("ids", "labels", "images", "network", "field", "extra_readers")
        )
        for route in meta["routes"]:
            prior = source[route]["views"]
            for name in ("single", *MAIN):
                pack[route]["views"][name] = {k: v for k, v in prior[name].items() if k != "local_std"}
        assert ids.isdisjoint(meta["ids"])
        ids.update(meta["ids"])
        labels.extend(meta["labels"])
        cohorts.extend([CASES[key]] * len(meta["ids"]))
        data.append(pack)
    assert len(ids) == len(labels) == 600
    fields = {}
    for route in meta["routes"]:
        fields[route] = {}
        for name, metrics in data[0][route]["views"].items():
            items = [p[route]["views"][name] for p in data]
            fields[route][name] = {
                k: np.concatenate([v[k] for v in items]) for k in metrics if k != "other"
            }
            fields[route][name]["other"] = {
                reader: np.concatenate([v["other"][reader] for v in items])
                for reader in align.READERS[1:]
            }
    return fields, np.asarray(labels), np.asarray(cohorts)


def compare(names):
    for method in MAIN:
        yield method + "_own", method + "_plain"
        for other in (method, "single", "mean"):
            for suffix in ("_new", "_fix", "_plain_sharp"):
                yield method + suffix, other
        for other in (
            method + "_plain",
            method + "_own",
            method + "_moved",
            method + "_fix",
            method + "_new",
            "anchor",
            "anchor_sharp",
            "mean_sharp",
        ):
            yield method + "_plain_sharp", other
    yield "mean_sharp", "mean"
    yield "anchor_sharp", "anchor"
    for m in ("variance", "middle"):
        yield "adaptive_plain_sharp", m + "_plain_sharp"


def run():
    tables = {k: [] for k in ("combined", "contrasts", "all_readers")}
    for case, keys in (
        ("primary", ["new", "audit", "colour"]),
        ("repeat", ["resample", "audit_repeat", "colour_repeat"]),
    ):
        fields, labels, groups = merge_cases(keys)
        w = stratum_weights(labels, groups)
        clean = fields["clean"]
        for group, rows in [
            ("clean", [clean]),
            ("fixed", [fields["pgd_ce_exact"], fields["pgd_margin_exact"]]),
        ]:
            for reader in align.READERS:
                data = {name: align.metrics(rows, reader, name, labels, clean) for name in clean}
                for name, metrics in data.items():
                    tables["combined"].append(align.aggregate(case, group, reader, name, metrics))
                tables["contrasts"].extend(
                    align.compare(
                        case,
                        group,
                        reader,
                        data,
                        w,
                        pairs=compare,
                        primary_suffix=("_plain_sharp", "_plain"),
                    )
                )
            if group == "fixed":
                tables["all_readers"].extend(align.consensus(case, rows, clean, clean, labels))
    for name, rows in tables.items():
        save("cifar_texture/refine/channels/luma/stability/" + name, rows)


if __name__ == "__main__":
    run()
