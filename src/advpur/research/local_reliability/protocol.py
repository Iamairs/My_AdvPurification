"""固定同一批单通道图、外部攻击缓存和各自的冻结权重。"""
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from ...common.artifacts import atomic_json, json_hash
from ...common.config import ROOT, resolve_path
from ..diffpure.mstar_linear.local_preconditioning import protocol as base, evaluate as ev
from ..divide_conquer import protocol as dc
from . import sampler


DOC = ROOT/"docs/research/local_reliability"
CONFIG = ROOT/"configs/research/local_reliability/mstar_linear.yaml"


def settings():
    opts = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    controls = dc.settings(opts["cohort"])
    if (opts["batch"] != controls["batch"] or opts["seed"]["pilot"] != controls["pilot_seed"]
            or [opts["seed"]["test"]] != controls["test_seeds"]):
        raise ValueError("样本分批或种子改变")
    for split in ("pilot", "test"):
        if len(opts[split]) != len(set(opts[split])) or not set(opts[split]) <= set(opts["plans"]):
            raise ValueError(f"{split} 未登记或重复方案")
    return opts, {name: sampler.Plan(**plan) for name, plan in opts["plans"].items()}


def locations(split):
    opts, _ = settings()
    prior = dc.settings(opts["cohort"])
    directory = resolve_path(prior["output"])/split
    source = base.read_json(directory/"protocol.json")
    if (source["split"] != split or len(source["ids"]) != {"test": 200, "pilot": 100}[split]
            or source["batch"] != opts["batch"] or source["mask_reader"] != "resnet18"
            or source["prior"] != "shared" or len(set(source["ids"])) != len(source["ids"])):
        raise ValueError("D&C 对照记录不符")
    if split == "test" and (list(source["inputs"]) != prior["groups"]
                            or json_hash(source["ids"]) != ev.SAMPLE_ID):
        raise ValueError("测试原片或固定攻击组改变")
    return resolve_path(opts["output"])/split, directory, source, prior


def input_table(split):
    out, _, meta, _ = locations(split)
    cfg = base.configuration()
    data = base.development(cfg)
    chips, groups, archive = ev.inputs(cfg, data, split)
    groups = {key: groups[key] for key in meta["inputs"]}
    if (meta["ids"] != chips.ids or meta["labels"] != chips.labels.tolist()
            or meta["resources"] != base.identity(cfg, data)
            or meta["archives"] != {k: v for k, v in archive.items() if k in groups}
            or meta["readers"] != base.read_json(ev.cross.TABLES/"protocol.json")["readers"]
            or meta["inputs"] != {k: dc.digest([v]) for k, v in groups.items()}):
        raise ValueError("原片、攻击缓存、配对版本或读者与 D&C 记录不符")
    return cfg, data, chips, groups, meta, out


def protocol(split, meta, policy, filename):
    opts, _ = settings()
    report = base.read_json(base.REPORT)["stages"]
    return dict(split=split, cohort_sha256=json_hash(meta), ids=meta["ids"], labels=meta["labels"],
                inputs=meta["inputs"], batch=opts["batch"], seed=opts["seed"][split],
                resources=meta["resources"], readers=meta["readers"],
                weights={k: {field: report[k][field] for field in ("sha256", "ema", "step")}
                         for k in ("shared", "direct75_20", "direct75_120")},
                arithmetic=policy, attention="math", code=dc.code_hashes(filename, sampler.__file__, __file__,
                    ev.__file__, Path(ev.__file__).parents[2]/"semantic_reverse/paired_path.py"))


def bind(folder, meta):
    path = folder/"protocol.json"
    if path.exists() and base.read_json(path) != meta:
        raise ValueError(f"拒绝混用不同推理版本，请另开输出目录 {path}")
    if not path.exists():
        atomic_json(path, meta)


def target(out, meta, name, plan, key):
    path = out/name/(key.replace("/", "__")+".pt")
    stamp = dict(protocol=json_hash(meta), plan=asdict(plan), variant=name, group=key,
                 input=meta["inputs"][key])
    return path, stamp


def read(out, meta, name, plan, key):
    path, stamp = target(out, meta, name, plan, key)
    result = ev.cross.cached(path, stamp)
    y = result["output"]
    if (y.shape != (len(meta["ids"]), 1, 128, 128) or not y.isfinite().all()
            or y.min() < 0 or y.max() > 1 or y.dtype != torch.float32):
        raise ValueError(f"无效图像 {path}")
    return result
