"""Class-level failures, matched clean/perturbed references and a split provenance check."""
from __future__ import annotations

import argparse
from collections import Counter
import numpy as np

import pair_tables as pt

TAB = pt.DOC/"tables"
CLASSES = pt.read(pt.DOC.parents[1]/"shared_restore/results/shared_test.json")["classes"]
SPLITS = ("dev", "test", "detail", "single_test")
BASE = "prior_180_single"
ROUTES = {"dev": ("clean", "pgd", "old"), "test": ("clean", "res8_pgd", "res8_autoattack")}


def metadata():
    path = pt.DOC.parents[4]/"data/shared/mstar_soc/3c1dd57b0a8c"
    manifest = pt.read(path/"dataset_manifest.json")
    if manifest["class_names"] != CLASSES or manifest["dataset_version"] != "mstar_soc_sqrt_v3_20261109":
        raise ValueError("Wrong dataset")
    rows = []
    development = pt.read(pt.DOC/"splits/dev.json")
    test = pt.read(pt.DOC/"splits/test.json")
    portions = {"dev": set(development["samples"]), "calibration": set(development["calibration"]),
                "test": set(test["samples"])}
    for part in ("train", "val", "test"):
        source = path/(part+".csv")
        chips = pt.csv_rows(source)
        known = {r["sample_id"] for r in chips}
        if (len(known) != len(chips) or not all(r["class"] == CLASSES[int(r["label"])] for r in chips)
                or part == "val" and known != portions["dev"] | portions["calibration"]
                or part == "test" and known != portions["test"]):
            raise ValueError("Partition differs from the experiment")
        for subset in (("dev", "calibration") if part == "val" else (part,)):
            selected = [r for r in chips if r["sample_id"] in portions.get(subset, known)]
            grouped = Counter((r["class"], r["depression_degrees"], r["target_serial"]) for r in selected)
            for (name, angle, vehicle), count in sorted(grouped.items()):
                rows.append(dict(partition=part, split=subset, name=name, angle_deg=angle, serial=vehicle,
                                 n=count, source=pt.sha(source), version=manifest["dataset_version"]))
    pt.write(TAB/"cohorts.csv", rows)
    print("verified", len(rows), "split-by-class memberships")


def compare_reference(ref, plain, base, clean, output, label, selected):
    """The MLP and the output are scored in the frozen current ResNet's label space."""
    top = ref == label
    out = output == label
    c = clean == label
    prev = base == label
    initial = plain == label
    def n(v):
        return pt.yes(selected & v)
    incorrect = selected & ~top
    votes = np.bincount(ref[incorrect].astype(int), minlength=len(CLASSES))
    return dict(n=pt.yes(selected), reference=n(top), output=n(out), before=n(initial), previous_ref=n(prev),
                clean_reference=n(c), ref_both_wrong=n(~c & ~top), ref_attacked_only_wrong=n(c & ~top),
                ref_changed=n(ref != clean), ref_same_error=n((ref == clean) & ~top),
                gain_over_previous=n(~prev & top), loss_vs_previous=n(prev & ~top),
                follows=n(ref == output), follows_error=n(~top & (ref == output)),
                kept=n(~top & initial & out), spoiled=n(~top & initial & ~out),
                wins_over_reference=n(~top & out), losses_to_reference=n(top & ~out),
                most_frequent_error=CLASSES[votes.argmax()] if votes.max() else "", most_frequent_n=int(votes.max()))


def report(split):
    main = "dev" if split == "dev" else "test"
    ids = pt.read(pt.DOC/"splits"/(split+".json"))["samples"]
    if ids != pt.read(pt.DOC/"splits"/(main+".json"))["samples"]:
        raise ValueError("Original chip order changed")
    roots = pt.DOC/"measurements"
    names = sorted(f.parent.name for f in roots.glob(f"*/{split}") if (f/"clean"/"complete.json").exists())
    if not names:
        raise ValueError("Missing groups")
    rows, matrices = [], []
    for route in ROUTES[main]:
        legacy = pt.records(roots/BASE/main/route, ids)
        old = legacy["plain"]["ref"]
        label = legacy["raw"]["label"]
        for tag in names:
            folder = roots/tag/split
            data = pt.records(folder/route, ids)
            clean = pt.records(folder/"clean", ids) if route != "clean" else data
            np.testing.assert_array_equal(data["raw"]["label"], label)
            np.testing.assert_array_equal(data["raw"]["res"], legacy["raw"]["res"])
            np.testing.assert_array_equal(clean["raw"]["res"], data["raw"]["res_orig"])
            for name in ("plain", "fit", "zero", "q50", "q90", "q50_15", "late", "b2", "input_q50"):
                if name not in data:
                    continue
                method = data[name]
                ref, out = method["ref"], method["res"]
                for yi in [None, *range(10)]:
                    selected = label == yi if yi is not None else np.ones(len(label), dtype=bool)
                    key = dict(model=tag, route=route, method=name, category=CLASSES[yi] if yi is not None else "all")
                    stat = compare_reference(ref, data["plain"]["res"], old, clean[name]["ref"], out, label, selected)
                    if stat["output"]-stat["reference"] != stat["wins_over_reference"]-stat["losses_to_reference"]:
                        raise ValueError("Incorrect disagreement counts")
                    rows.append(dict(**key, **stat))
                    if yi is not None and name == "plain":
                        votes = np.bincount(ref[selected].astype(int), minlength=len(CLASSES))
                        matrices.append(dict(model=tag, route=route, truth=CLASSES[yi], n=pt.yes(selected),
                                             **{key: int(count) for key, count in zip(CLASSES, votes, strict=True)}))
            print("verified paired references", split, route, tag, flush=True)
    pt.write(TAB/split/"class_reference.csv", rows)
    pt.write(TAB/split/"ref_confusion.csv", matrices)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("parts", nargs="+", choices=("cohorts", *SPLITS))
    for part in args.parse_args().parts:
        if part == "cohorts":
            metadata()
        else:
            report(part)
