"""固定新 200 张 ID。只读当前线性包，排除三个既有样本组和官方校准图。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
import yaml

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import json_hash
from advpur.research.diffpure.mstar_linear import resources, sampled
from advpur.research.local_reliability import protocol as p, routing as r
from scripts.research.local_reliability import report


CFG = p.CONFIG.parent/"adaptive.yaml"
DOC = p.DOC/"adaptive/holdout"


def settings():
    opts = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    if (opts["prior"] != "direct75_120" or opts["seed"] != 101010 or opts["batch"] != 10 or
            opts["n_each_class"] != 20 or opts["window"] != r.WINDOW or opts["probe"] != 1 or
            opts["diagnostic"] != r.INDEX or opts["calibration_rms255"] != r.CUTOFF or
            opts["primary_levels"] != [60, 120] or opts["routes"][0] != "clean" or
            len(set(opts["routes"])) != len(opts["routes"])):
        raise ValueError("与固定实验方案不一致")
    import csv
    with (DOC.parent/"development/probes.csv").open(encoding="utf-8", newline="") as f:
        stable = [float(row["stable_12"]) for row in csv.DictReader(f)
                  if row["split"] == "pilot" and row["group"] == "clean"]
    if len(stable) != 100 or round(np.quantile(stable, opts["calibration"]), 8) != r.CUTOFF:
        raise ValueError("干净验证片的校准结果变化")
    return opts


def select(cfg, data, opts):
    cross = p.ev.cross
    earlier, archive, first = cross.cohort(cfg)
    old = p.base.read_json(p.DOC/"results/test/protocol.json")["meta"]
    previous = p.base.read_json(cross.TABLES/"protocol.json")
    blocked = first.ids+earlier.ids+old["ids"]
    if (len(blocked) != 600 or len(set(blocked)) != 600 or json_hash(old["ids"]) != p.ev.SAMPLE_ID
            or previous["ids"] != earlier.ids or old["readers"] != previous["readers"]):
        raise ValueError("历史排除集或分类器校验失败")
    pool = list(map(int, archive.evaluation))
    new = cross.select(archive.ids, archive.labels, pool, blocked, per_class=opts["n_each_class"])
    if (set(blocked+data["train"].ids+data["val"].ids).intersection(new) or len(set(new)) != 200
            or json_hash(new) != opts["ids_sha256"]):
        raise ValueError("样本重叠")
    positions = [archive.index[idx] for idx in new]
    chips = resources.Chips(torch.from_numpy(archive.clean[positions]),
                torch.from_numpy(archive.labels[positions]).long(), new, {})
    if not torch.equal(chips.labels, torch.arange(10).repeat(20)):
        raise ValueError("顺序或类别比例变化")
    meta = dict(pool=len(pool), selection=cross.SALT, ids=new, indices=positions, ids_sha256=json_hash(new),
                excluded=[json_hash(g) for g in (first.ids, earlier.ids, old["ids"])],
                labels=chips.labels.tolist(), readers=old["readers"], weight=old["weights"][opts["prior"]],
                checksums=sampled.SUMS, seed=opts["seed"], batch=opts["batch"], arithmetic=old["arithmetic"])
    return archive, chips, meta


def load():
    opts = settings()
    cfg = p.base.configuration()
    data = p.base.development(cfg)
    archive, chips, meta = select(cfg, data, opts)
    groups = {"clean": chips.clean}
    archived, cached = {}, {}
    for route in opts["routes"][1:]:
        source, attack = route.split("/")
        reader = meta["readers"][source]
        x, pred, item = sampled.fetch(archive, chips, source, reader, attack)
        alg, eps, denom = attack.split("_")
        spec = item["attack"]
        if (denom != "255" or spec["norm"] != "Linf" or spec["name"] != alg or
                abs(spec["epsilon"]-int(eps)/255) > 1.e-8 or
                (alg == "pgd" and (spec["steps"] != 20 or not spec["random_start"]
                                  or abs(spec["step_size"]-spec["epsilon"]/4) > 1.e-8)) or
                (alg == "autoattack" and (spec["version"] != "standard" or spec["steps"] != 100))):
            raise ValueError(route)
        archived[route] = dict(**item, reader=reader, cached_correct=int(pred.eq(chips.labels).sum()))
        groups[route], cached[route] = x, pred
    meta.update(inputs={key: p.dc.digest([x]) for key, x in groups.items()}, archives=archived,
                resources=p.base.identity(cfg, data), reader_order=list(report.READERS))
    if meta["resources"] != p.base.read_json(p.DOC/"results/test/protocol.json")["meta"]["resources"]:
        raise ValueError("资源版本变化")
    return cfg, data, opts, chips, groups, cached, meta


if __name__ == "__main__":
    opts = settings()
    cfg = p.base.configuration()
    _, _, spec = select(cfg, p.base.development(cfg), opts)
    print(spec["ids_sha256"], spec["excluded"])
