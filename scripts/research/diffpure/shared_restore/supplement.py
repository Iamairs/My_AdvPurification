"""Close the prespecified checks on supervision, pretraining and run-to-run variability."""
import argparse
from pathlib import Path

import freeze
import isolate
import tables

MODES = isolate.MODES
SEEDS = (2691, 2751)
NATIVE = {"none": "off", "self": "self", "early": "pair"}
CONTRASTS = (("read", "image"), ("low", "read"), ("low", "image"), ("both", "low"),
             ("early", "both"), ("early", "low"), ("low", "scratch"), ("noscore", "plain"),
             ("low", "noscore"), ("scratch", "plain"), ("low", "plain"), ("low", "color"))


def one_stage():
    entries, initial, heads, data = [], {}, set(), set()
    for mode in MODES:
        folder = isolate.DEST/isolate.name(mode)
        cfg, done = [freeze.read(folder/key) for key in ("protocol.json", "complete.json")]
        obj = cfg["objective"]
        if (obj != isolate.attribution.settings(mode) or cfg["mode"] != mode
                or done["step"] != isolate.STEPS or done["count"] != 24649282
                or done["protocol"] != isolate.s.json_hash(cfg)):
            raise ValueError("Incomplete isolation training")
        if initial.setdefault(obj["pretrained"], done["initial"]) != done["initial"]:
            raise ValueError("Unequal initialization")
        heads.add(done["initial_heads"])
        data.add((done["targets"], cfg["train"], cfg["seed"], cfg["steps"]))
        tag = "iso_"+mode
        entries.append(dict(group=tag, scope="all", run=isolate.name(mode), parameters=done["parameters"],
                            step=isolate.STEPS, methods={tag: freeze.option(NATIVE[obj["source"]])}, extra_fields=[]))
    if len(heads) != 1 or len(data) != 1 or len(set(initial.values())) != 2:
        raise ValueError("Unmatched data, heads or starting models")
    pairs = [["iso_"+a, "iso_"+b] for a, b in CONTRASTS]
    pairs.extend(["iso_"+a, "raw"] for a in MODES)
    pairs.append(["integrated", "iso_low"])
    return entries, pairs


def duplicates(plan):
    chosen = plan["choices"]["primary"]
    prefix, mode, _, _, _ = chosen["model"].split("_")
    entries, pairs = [], []
    for initial in SEEDS:
        name = "repeat_"+str(initial)
        run = freeze.name(prefix, mode, seed=initial+20, initial=initial)
        entries.append(freeze.entry(prefix, run, name, "all", {name: chosen["method"]}))
        pairs.extend([[name, "integrated"], [name, "raw"]])
    return entries, pairs


def extended(plan, condition):
    entries, pairs = one_stage() if condition == "isolate" else duplicates(plan)
    return dict(tag=condition, panel=plan["panel"], plan=isolate.s.json_hash(plan), models=entries,
                groups=["foundation", "selected"]+[e["group"] for e in entries], comparisons=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("condition", choices=["repeat", "isolate"])
    args = p.parse_args()
    base = freeze.read(tables.DOC.parents[4]/args.plan)
    if base != freeze.primary(base["source"]):
        raise ValueError("Different source selection")
    config = extended(base, args.condition)
    freeze.exact(freeze.ROOT/(args.condition+".json"), config)
    print(config["groups"])
