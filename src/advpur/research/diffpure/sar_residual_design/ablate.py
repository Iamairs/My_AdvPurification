"""Pre-test choice and one-factor controls, with matched network size and observations."""

import csv

from . import protocol as p
from .train import DOC, Study, Trial, archive, references, run_trial


def records(name):
    with (DOC / f"{name}.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def choose(rows):
    accepted = [r for r in rows if int(r["pass_val"])]
    if accepted:
        return min(accepted, key=lambda r: (float(r["rmse"]), -int(r["correct"])))
    return min(rows, key=lambda r: (-int(r["correct"]), float(r["rmse"])))


def main_trial(root):
    row = choose(records("supervision"))
    payload = p.read(root / "runs" / (row["name"] + ".json"))
    if row["sha256"] != payload["sha256"]:
        raise ValueError("Changed validation run")
    return Trial(**payload["identity"]["trial"])


def controls(main):
    yield main
    for mode in ("pixel", "tied", "texture", "global"):
        yield Trial(main.kind, main.weight, mode)
    for pair in ("raw", "weak", "filter"):
        yield Trial(main.kind, main.weight, pair=pair)
    for kind in ("fixed", "floor", "upper", "dynamic", "ce"):
        if main.kind != kind:
            yield Trial(kind, main.weight)
    yield Trial("reconstruction", 0.0)


def matched(main):
    # Compare fidelity trade-offs across the same prespecified weaker settings.
    for weight in (3.0, 10.0, 30.0):
        for mode in ("dual", "tied", "texture", "pixel"):
            yield Trial(main.kind, weight, mode)
        for kind in ("upper", "ce"):
            yield Trial(kind, weight)


def run(cfg, plan, root, device):
    study = Study(cfg, plan, root, device)
    ref = references(study)
    main = main_trial(root)
    for stage, sequence in (("ablation", controls(main)), ("matched", matched(main))):
        results = []
        for trial in sequence:
            results.append(run_trial(study, trial, ref))
            archive(results, ref, plan, stage)
