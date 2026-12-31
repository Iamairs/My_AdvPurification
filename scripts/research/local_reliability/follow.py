"""追加对照，单卡串行，可直接重放第一轮已生成的图像。"""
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
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import protocol as p, sampler as s, refinement as f
from scripts.research.local_reliability.report import Table


def settings():
    cfg = yaml.safe_load((p.CONFIG.parent/"refinement.yaml").read_text(encoding="utf-8"))
    groups = cfg["plans"]
    if (set(groups["direction"]) != set(f.DIRECTIONS) or set(groups["fidelity"]) != set(f.FUSIONS)
            or set(groups["masks"]) != set(f.MASKS) or cfg["prior"] != "direct75_20" or cfg["mask_prior"] != "shared"):
        raise ValueError("未绑定权重或未登记对照")
    return cfg


def secondary(tab):
    cfg = settings()
    out = p.resolve_path(cfg["output"])/tab.split
    stamp = dict(first=json_hash(tab.meta), spec=cfg, code=p.dc.code_hashes(__file__, f.__file__, f.dc.__file__))
    return out, stamp


def target(tab, name, group):
    out, stamp = secondary(tab)
    return out/name/(group.replace("/", "__")+".pt"), dict(
        protocol=json_hash(stamp), name=name, group=group, image=tab.meta["inputs"][group])


def read(tab, name, group):
    out, stamp = secondary(tab)
    if p.base.read_json(out/"protocol.json") != stamp:
        raise ValueError("追加验证代码或资源不匹配")
    path, identity = target(tab, name, group)
    rec = p.ev.cross.cached(path, identity)
    output = rec["output"]
    if (output.shape != (len(tab.labels), 1, 128, 128) or not output.isfinite().all()
            or output.min() < 0 or output.max() > 1):
        raise ValueError(path)
    return rec


def mask_images(purifier, x, z, seed, names):
    masks = f.response_masks(purifier, x, z)
    result = {}
    for name in names:
        mask = masks[name]
        if not (mask.flatten(1).sum(1) == int(.15*128**2)).all():
            raise ValueError("掩码面积改变")
        torch.cuda.manual_seed(seed)
        output = f.dc.sample(purifier.model, x, f.dc.Plan(fraction=.15), mask)
        result[name] = (output, mask.bool())
    return result


def direction_images(purifier, x, z, names, old, slc):
    obs = purifier.observe(x, z, s.Plan())
    result = {}
    for name in names:
        if name in f.FUSIONS:
            out = f.restore(x, old[f.fusion_source(name)][slc].to(x.device), obs, name)
        else:
            out = f.intervention(purifier, x, z, obs, name)
        result[name] = (out, None)
    return result


@torch.no_grad()
def run(split, suites):
    device = p.base.device()
    cfg, data, chips, groups, source, _ = p.input_table(split)
    readers = p.ev.networks(cfg, data, device)
    tab = Table(split)
    out, stamp = secondary(tab)
    p.bind(out, stamp)
    options = settings()
    names = [m for suite in suites for m in options["plans"][suite]]
    if len(names) != len(set(names)):
        raise ValueError("对照重复")
    start = time.monotonic()
    print(split, names, len(chips), "seed", tab.seed, flush=True)
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != source["arithmetic"]:
            raise ValueError("数值条件改变")
        for mask_mode in (False, True):
            variants = [k for k in names if (k in f.MASKS) == mask_mode]
            if not variants:
                continue
            prior = options["mask_prior" if mask_mode else "prior"]
            model, process = p.base.audited(cfg, prior, device)
            purifier = s.Purifier(model, process).eval()
            batch = tab.meta["batch"]
            table = defaultdict(list)
            for key, values in groups.items():
                todo = [k for k in variants if not target(tab, k, key)[0].with_suffix(".json").exists()]
                replay = {f.fusion_source(k) for k in todo if k in f.FUSIONS}
                if "actual_positive" in todo:
                    replay.add("positive")
                old = {k: tab.load(k, key)["output"] for k in replay}
                payloads = defaultdict(list)
                scores = defaultdict(list)
                masks = defaultdict(list)
                if todo:
                    for j, i in enumerate(range(0, len(chips), batch)):
                        slc = slice(i, i+batch)
                        x, y = values[slc].to(device), chips.clean[slc].to(device)
                        seed = tab.seed+j
                        torch.cuda.manual_seed(seed)
                        z = torch.randn_like(x)
                        if mask_mode:
                            results = mask_images(purifier, x, z, seed, todo)
                        else:
                            results = direction_images(purifier, x, z, todo, old, slc)
                        for name, (output, mask) in results.items():
                            info = p.ev.stats(output, y, x, readers)
                            if name == "actual_positive":
                                info["replay_error"] = (output-old["positive"][slc].to(device)).abs().flatten(1).amax(1)
                            if mask is not None:
                                masks[name].append(mask.cpu())
                            payloads[name].append(output.cpu())
                            scores[name].append({k: v.cpu() for k, v in info.items()})
                        print(prior, key, f"{i+len(x)}/{len(chips)}", round(time.monotonic()-start, 1), "s", flush=True)
                for name in variants:
                    if name in todo:
                        path, identity = target(tab, name, key)
                        metrics = {k: torch.cat([row[k] for row in scores[name]]) for k in scores[name][0]}
                        record = dict(output=torch.cat(payloads[name]), scores=metrics,
                                      mask=torch.cat(masks[name]) if name in masks else None)
                        p.ev.cross.stamped_save(path, record, identity)
                    row = read(tab, name, key)
                    info = p.ev.summarize(row["scores"], chips.labels, "resnet18")
                    if name == "actual_positive":
                        ref = tab.load("positive", key)
                        info["max_abs"] = row["scores"]["replay_error"].max().item()
                        info["prediction_diff"] = sum(int((ref["scores"][k] != row["scores"][k]).sum())
                                                      for k in p.ev.READERS)
                    table[name].append(dict(group=key, **info))
                    print(f"{name} {key}: {info['origin']} / {len(chips)}, other {info['others']:.4f}, "
                          f"RMSE {info['rmse']:.3f}, SSIM {info['ssim']:.4f}", flush=True)
            for name, rows in table.items():
                p.base.save_csv(out/name/"summary.csv", rows)
            del model, purifier
        print("peak allocated GB", round(torch.cuda.max_memory_allocated()/1.e9, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("pilot", "test"))
    parser.add_argument("--suites", nargs="+", choices=("direction", "fidelity", "masks"),
                        default=["direction", "fidelity", "masks"])
    args = parser.parse_args()
    run(args.split, args.suites)
