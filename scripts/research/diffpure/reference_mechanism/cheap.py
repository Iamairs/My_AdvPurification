"""Expand the inexpensive controls where validation optima were at the grid edge."""
import sys
import time

import torch

from common import (OUT, DOC, atomic_json, begin, capture, dev_data, evaluation, fetch, json_hash, load,
                    metric, paths, read, reg, ro, save, sha, tr, valid, write_rows)
from sweep import cohort, extract, filters, results
from sweep_score import record

GRID = ([f"gauss_{s}" for s in (5, 6, 8, 10, 12, 16)] +
        [f"add_{s}" for s in (80, 96, 128, 180)] + [f"median_{s}" for s in (7, 9)] +
        [f"mix_{s}_{n}" for s in (1, 2, 4, 6) for n in (16, 48, 80)])
GROUPS = ("gauss", "add", "median", "mix")


def apply(name, x, eps):
    if name.startswith("mix_"):
        _, s, noise = name.split("_")
        return filters.gaussian(x+eps*(float(noise)/255), float(s)).clamp(0, 1)
    return filters.transform(name, None, x, eps)


def select(rows):
    wins = {}
    for family in GROUPS:
        hits = {}
        for r in rows:
            if r["method"].startswith(family+"_") and r["layers"] == "123":
                hits.setdefault(r["method"], {})[r["route"]] = r["correct"]
        for criterion in ("constrained", "balanced", "attack"):
            names = [name for name, pair in hits.items()
                     if criterion != "constrained" or pair["clean"]/413 >= .97]
            if names:
                wins[f"{family}_{criterion}"] = max(names, key=lambda n: (
                    hits[n]["pgd"] + (hits[n]["clean"] if criterion == "balanced" else 0),
                    hits[n]["clean"]))
    return dict(validation=json_hash(rows), winners=wins, confirm=list(dict.fromkeys(wins.values())))


@torch.no_grad()
def main(device):
    spec = begin(device)
    train = fetch(spec, "train", "clean")
    net = paths.classifier(spec, device)
    cpu = paths.classifier(spec, "cpu")
    meta = dict(train=json_hash(train["ids"]), source=json_hash(spec), code=sha(__file__),
                sweep=sha(capture.__file__), filters=sha(filters.__file__), grid=GRID,
                torch=str(torch.__version__), device=device)
    paths.write_once(DOC/"cheap.json", meta)
    start = time.monotonic()
    for split in ("train", "val", "test"):
        names = GRID if split != "test" else read(DOC/"cheap_selection.json")["confirm"]
        group = cohort(spec, split, device)
        if split != "train":
            raw = results(spec, "raw", split)
            assert raw["ids"] == group[0]
            teacher = tr.blocks(raw["stats"]["clean"])[3][:, :512]
        rows, items = [], {}
        for name in names:
            folder = OUT/"cheap"/name
            identity = [json_hash(meta), name, split]
            path = folder/f"{split}.pt"
            if not valid(path, identity):
                obs = extract(net, None, name, group, device, fn=lambda x, e: apply(name, x, e))
                save(path, obs, identity)
            if split == "train":
                continue
            obs = load(path, identity)
            inputs = load(folder/"train.pt", [json_hash(meta), name, "train"])
            assert inputs["ids"] == train["ids"]
            # Use the same joint head for model selection; run all layer controls only for confirmation.
            if split == "val":
                model = ro.SemanticReference(reg.select(inputs["stats"]["clean"]), train["deep"][:, 0])
                for route, v in obs["stats"].items():
                    pred = model(reg.select(v))
                    rows.append(dict(split=split, method=name, layers="123", route=route,
                                     **metric(cpu.backbone.fc, pred, obs["y"], teacher)))
            else:
                record(cpu, name, inputs["stats"]["clean"], obs, train["deep"][:, 0],
                       split, teacher, rows, items)
            print(split, name, [r["correct"] for r in rows if r["method"] == name
                               and r["layers"] == "123"], round(time.monotonic()-start, 1), flush=True)
        if split != "train":
            write_rows(DOC/f"cheap_{split}.csv", rows)
            if split == "val":
                paths.write_once(DOC/"cheap_selection.json", select(rows))
            else:
                write_rows(DOC/"cheap_test_pred.csv", list(items.values()))


if __name__ == "__main__":
    main(sys.argv[1])
