"""固定采样器，交换低噪响应或反向过程的权重，检查噪声耦合。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import yaml

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import coupling as c, protocol as p, refinement as f, sampler as s
from scripts.research.local_reliability import follow
from scripts.research.local_reliability.report import Table


def settings():
    cfg = yaml.safe_load((p.CONFIG.parent/"coupling.yaml").read_text(encoding="utf-8"))
    if ({k: tuple(v) for k, v in cfg["weights"].items()} != c.WEIGHTS
            or tuple(cfg["controls"]) != c.CONTROLS or cfg["probe"] != c.PLAN.probe
            or cfg["level"] != c.PLAN.level):
        raise ValueError("权重、时标或对照不匹配")
    return cfg


def binding(tab):
    cfg = settings()
    folder = p.resolve_path(cfg["output"])/tab.split
    meta = dict(first=json_hash(tab.meta), previous=json_hash(follow.secondary(tab)[1]), spec=cfg,
                code=p.dc.code_hashes(__file__, c.__file__, f.__file__))
    return folder, meta


def target(folder, meta, name, key):
    if name not in c.WEIGHTS and name not in c.CONTROLS:
        raise ValueError(name)
    path = folder/name/(key.replace("/", "__")+".pt")
    stamp = dict(protocol=json_hash(meta), name=name, group=key)
    return path, stamp


def read(tab, name, key):
    folder, meta = binding(tab)
    if p.base.read_json(folder/"protocol.json") != meta:
        raise ValueError("归因对照缓存不匹配")
    rec = p.ev.cross.cached(*target(folder, meta, name, key))
    out = rec["output"]
    if (out.dtype != torch.float32 or out.shape != (len(tab.labels), 1, 128, 128)
            or not out.isfinite().all() or out.min() < 0 or out.max() > 1):
        raise ValueError((name, key))
    return rec


@torch.no_grad()
def run(split):
    device = p.base.device()
    cfg, data, chips, groups, cohort, _ = p.input_table(split)
    readers = p.ev.networks(cfg, data, device)
    tab = Table(split)
    folder, meta = binding(tab)
    p.bind(folder, meta)
    batch = tab.meta["batch"]
    log = defaultdict(list)
    start = time.monotonic()
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != cohort["arithmetic"]:
            raise ValueError("浮点计算模式变化")
        # 交换分支同时持有两份权重，仅作诊断。正式方案只用一份。
        plan = [([c.WIDE], ["wide_positive"]),
                ([c.PAIRED, c.CLEAN], [m for m in c.WEIGHTS if m != "wide_positive"]+list(c.CONTROLS))]
        for priors, names in plan:
            nets = {prior: s.Purifier(*p.base.audited(cfg, prior, device)).eval() for prior in priors}
            for key, images in groups.items():
                todo = [k for k in names if not target(folder, meta, k, key)[0].with_suffix(".json").exists()]
                plus = follow.read(tab, "actual_positive", key)["output"] if "symmetric" in todo else None
                saved, stats = defaultdict(list), defaultdict(list)
                if todo:
                    for j, i in enumerate(range(0, len(images), batch)):
                        slc = slice(i, i+batch)
                        x, clean = images[slc].to(device), chips.clean[slc].to(device)
                        torch.cuda.manual_seed(tab.seed+j)
                        z = torch.randn_like(x)
                        values = {}
                        for name in todo:
                            if name in c.WEIGHTS:
                                first, path = c.WEIGHTS[name]
                                values[name] = c.exchange(nets[first], nets[path], x, z)
                        controls = set(todo).intersection(c.CONTROLS)
                        if controls:
                            values.update(c.controls(nets[c.PAIRED], x, z, controls,
                                          plus=None if plus is None else plus[slc].to(device)))
                        if set(values) != set(todo):
                            raise ValueError("对照缺失")
                        for name, image in values.items():
                            info = p.ev.stats(image, clean, x, readers)
                            saved[name].append(image.cpu())
                            stats[name].append({k: v.cpu() for k, v in info.items()})
                        print(split, priors, key, f"{i+len(x)}/{len(images)}", round(time.monotonic()-start, 1), "s")
                for name in names:
                    if name in todo:
                        path, stamp = target(folder, meta, name, key)
                        scores = {k: torch.cat([r[k] for r in stats[name]]) for k in stats[name][0]}
                        rec = dict(output=torch.cat(saved[name]), scores=scores)
                        p.ev.cross.stamped_save(path, rec, stamp)
                    row = read(tab, name, key)
                    info = p.ev.summarize(row["scores"], chips.labels, "resnet18")
                    log[name].append(dict(group=key, **info))
                    print(name, key, info["origin"], f"other {info['others']:.4f}",
                          f"RMSE {info['rmse']:.4f} SSIM {info['ssim']:.4f}", flush=True)
            del nets
    for name, rows in log.items():
        p.base.save_csv(folder/name/"summary.csv", rows)
    print("peak allocated GB", round(torch.cuda.max_memory_allocated()/1.e9, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("pilot", "test"))
    run(parser.parse_args().split)
