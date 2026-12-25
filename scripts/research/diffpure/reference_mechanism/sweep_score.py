"""Separate learned readout from input transformation on fixed pairs."""
import sys

import torch

from common import (DOC, begin, capture, fetch, json_hash, metric, paths, read,
                    read_csv, reg, ro, sha, tr, write_rows)
from sweep import METHODS, LEVELS, results


def decide(rows):
    by_name = {}
    for row in rows:
        if row["split"] == "val" and row["layers"] == "123":
            by_name.setdefault(row["method"], {})[row["route"]] = row["correct"]
    if set(by_name) != set(METHODS):
        raise ValueError("Missing validation condition")

    def choose(names, objective):
        choices = [(name, by_name[name]) for name in names]
        if objective == "constrained":
            choices = [(name, v) for name, v in choices if v["clean"]/413 >= .97]
        if not choices:
            return None
        return max(choices, key=lambda p: (
            p[1]["pgd"] + (p[1]["clean"] if objective == "balanced" else 0), p[1]["clean"]))[0]

    winners = {}
    for group in ("dm", "gauss", "add", "median", "wiener", "q"):
        candidates = [m for m in METHODS if m.startswith(group+"_")]
        for objective in ("constrained", "balanced", "attack"):
            winners[f"{group}_{objective}"] = choose(candidates, objective)
    selected = list(dict.fromkeys(["raw", "dm_180", "q_180"] + [v for v in winners.values() if v]))
    return dict(winners=winners, confirm=selected, validation=json_hash(rows))


def record(net, method, train, group, deep, split, label, rows, items):
    fc = net.backbone.fc
    x = group["stats"]
    teacher = label
    actual = group["y"]
    for layers in ("fc", "1", "2", "3", "4", "123", "1234"):
        if layers == "fc":
            pred = {k: tr.blocks(v)[3][:, :512] for k, v in x.items()}
        else:
            model = ro.SemanticReference(reg.select(train, layers), deep)
            pred = {k: model(reg.select(v, layers)) for k, v in x.items()}
        clean = pred["clean"]
        for route, v in pred.items():
            bias, delta = clean-teacher, v-clean
            total = (v-teacher).square().mean()
            crossed = 2*(delta*bias).mean()
            torch.testing.assert_close(total, bias.square().mean()+delta.square().mean()+crossed)
            rows.append(dict(split=split, method=method, layers=layers, route=route,
                             **metric(fc, v, actual, teacher), bias=float(bias.square().mean()),
                             drift=float(delta.square().mean()), crossed=float(crossed),
                             image_error=float(group["error"][route].mean()),
                             image_drift=float(group["drift"][route].mean())))
            if layers == "123":
                decisions = fc(v).argmax(1).tolist()
                for sid, y, d in zip(group["ids"], actual.tolist(), decisions):
                    row = items.setdefault((route, sid), dict(route=route, sample=sid, label=y))
                    if row["label"] != y:
                        raise ValueError("Changed labels")
                    row[method] = d


@torch.no_grad()
def main(split):
    if split not in ("val", "test"):
        raise ValueError(split)
    spec = begin()
    net = paths.classifier(spec, "cpu")
    train = fetch(spec, "train", "clean")
    raw = results(spec, "raw", split)
    teacher = tr.blocks(raw["stats"]["clean"])[3][:, :512]
    methods = METHODS if split == "val" else read(DOC/"selection.json")["confirm"]
    rows, items = [], {}
    for method in methods:
        dev = results(spec, method, "train")
        obs = results(spec, method, split)
        if (dev["ids"] != train["ids"] or obs["ids"] != raw["ids"] or
                not torch.equal(obs["y"], raw["y"])):
            raise ValueError("Different cohort in sweep")
        record(net, method, dev["stats"]["clean"], obs, train["deep"][:, 0], split,
               teacher, rows, items)
        print(split, method, [r["correct"] for r in rows if r["method"] == method
                              and r["layers"] == "123"], flush=True)
    write_rows(DOC/f"sweep_{split}.csv", rows)
    write_rows(DOC/f"sweep_{split}_pred.csv", list(items.values()))
    if split == "val":
        paths.write_once(DOC/"selection.json", decide(rows))
    else:
        old = read_csv(capture.DOC/"fixed/test_images.csv")
        diff = [r for r in old if int(r["pred_joint"]) != items[r["route"], r["sample"]]["dm_180"]]
        print("180 decision mismatches vs original batch sizes", len(diff))


if __name__ == "__main__":
    main(sys.argv[1])
