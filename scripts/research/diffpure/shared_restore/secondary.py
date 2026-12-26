"""Inputs only for changes in perturbation magnitude and in the vehicle serial number."""
from collections import Counter
import sys
import torch

import study as s
import panels
import cross_vehicle as vv
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs

ROOT = s.ROOT/"secondary"
DEST = s.DOC/"secondary"


def half(spec):
    ds = s.paths.split(spec, "test")
    primary = panels.pack()
    ids, y, clean = primary["ids"], primary["y"], primary["views"]["clean"]
    views = {}
    groups = {}
    for key, (arch, run) in panels.MODELS.items():
        path, reference = panels.checkpoint(spec, key)
        settings = []
        for attack in spec["config"]["attacks"]:
            mode = attack["algorithm"]
            group = f"{arch}/{mode}_4_255"
            route = key+"4_"+mode
            values = dict(attack, epsilon=4/255, cache_group=group, name=route)
            if mode == "pgd":
                values["step_size"] = 1/255
            settings.append(values)
        store = panels.ROOT/panels.RUN[run]
        archive = MstarStandardAttackInputs(store, ds, settings, reference)
        for attack in settings:
            name = attack["name"]
            views[name] = archive.batch(name, clean, y, ids)
        groups[key] = dict(archive.provenance, filename=path.name, path=store.relative_to(s.paths.ROOT).as_posix())
    tags = dict(groups=groups, panel=s.json_hash(s.read(panels.DEST/"protocol.json")))
    return dict(ids=ids, y=y, clean=clean, views=views), tags


def vehicle(spec):
    samples, tags = vv.get_vv(spec)
    primary = s.paths.OUT/"vv"/"protocol.json"
    cfg = s.read(primary)
    if (cfg["attack"]["steps"] != 20 or cfg["attack"]["epsilon"] != 8/255 or cfg["source"] != s.PARENT
            or len(set(samples["ids"])) != 3569 or set(samples["y"].tolist()) != {1, 7}
            or (samples["raw"]-samples["raw_pgd"]).abs().max() > 8/255+2e-6):
        raise ValueError("Unexpected EOC cohort")
    original = s.read_csv(s.paths.DOC/"soc_angles.csv")
    serials = {(r["name"], r["serial"]) for r in original}
    other = {(r["name"], r["serial"]) for r in tags}
    if serials & other or len(other) != 7:
        raise ValueError("Overlapping EOC serial numbers")
    histogram = dict(Counter(r["name"]+"_"+r["serial"] for r in tags))
    return dict(ids=samples["ids"], y=samples["y"], clean=samples["raw"],
                views=dict(clean=samples["raw"], pgd=samples["raw_pgd"])), dict(source=s.json_hash(cfg), counts=histogram)


def read(name):
    meta = s.read(DEST/(name+".json"))
    if meta["source"] != s.PARENT or meta["code"] != s.sha(__file__):
        raise ValueError("Secondary observations changed")
    return s.load(ROOT/(name+".pt"), [s.json_hash(meta)]), meta


if __name__ == "__main__":
    settings = s.setup("cpu")
    for mode in sys.argv[1:]:
        data, tags = {"half": half, "vehicle": vehicle}[mode](settings)
        metadata = dict(name=mode, source=s.PARENT, ids=s.json_hash(data["ids"]), labels=s.json_hash(data["y"].tolist()),
                        n=len(data["ids"]), routes=list(data["views"]), code=s.sha(__file__), input=tags)
        s.paths.write_once(DEST/(mode+".json"), metadata)
        path, key = ROOT/(mode+".pt"), [s.json_hash(metadata)]
        if not s.valid(path, key):
            s.save(path, data, key)
        read(mode)
        print(mode, metadata["n"], metadata["routes"])
