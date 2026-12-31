"""一次预先固定的跨来源 PGD-20 对照。以每种攻击的源模型分别读图。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import protocol as p, sampler as s, fidelity as f, refinement as ref
from scripts.research.local_reliability import fidelity, follow, report as rep, transfer


VIT = "vit_tiny_patch16"
RES = "resnet18"
GROUP = VIT+"/pgd_8_255"
METHODS = ("raw", "direct20", "direct120", "double_probe", "single", "positive", "end_plus",
           "dark_noise", "dim_constant")
NAMES = (*METHODS, "probe_one")
FOLDER = p.resolve_path("outputs/local_reliability/source_check_v1")
DOC = p.DOC/"results/source_check"


def reference(tab, name, key):
    if name in f.PLANS:
        return fidelity.read(tab, name, key)
    if name in ref.FUSIONS:
        return follow.read(tab, name, key)
    return tab.load(name, key)


def identity(tab, archived, obs):
    return dict(cohort=json_hash(tab.meta), previous=json_hash(fidelity.common(tab)[1]), source=GROUP,
                archive=archived, fixed=p.dc.digest([obs]), methods=list(NAMES), labels=tab.labels.tolist(),
                ids=json_hash(tab.meta["ids"]), readers=list(rep.READERS), seed=tab.seed, batch=tab.meta["batch"],
                code=p.dc.code_hashes(__file__, f.__file__, ref.__file__, f.c.__file__, rep.__file__))


def target(meta, name):
    return FOLDER/(name+".pt"), dict(protocol=json_hash(meta), method=name, input=meta["fixed"])


def predict(net, x, z, name):
    if name == "raw":
        return x
    if name in f.PLANS:
        return f.purify(net, x, z, name)
    if name == "positive":
        return ref.positive_only(net, x, z)
    if name == "end_plus":
        return ref.refine(net, x, z, name)
    return net(x, z, p.settings()[1][name])


@torch.no_grad()
def collect(tab):
    dev = p.base.device()
    cfg = p.base.configuration()
    data = p.base.development(cfg)
    chips, groups, archives = p.ev.inputs(cfg, data, "test")
    nets = p.ev.networks(cfg, data, dev)
    if (chips.ids != tab.meta["ids"] or not torch.equal(chips.labels, tab.labels)
            or not torch.equal(chips.clean, tab.load("raw", "clean")["output"])
            or archives[GROUP]["reader"] != tab.meta["readers"][VIT]
            or archives[GROUP]["attack"] != tab.old["archives"][tab.groups[1]]["attack"]
            or p.base.identity(cfg, data) != tab.meta["resources"]):
        raise ValueError("来源、图像、预算或读者未对齐")
    meta = identity(tab, archives[GROUP], groups[GROUP])
    p.bind(FOLDER, meta)
    batch = tab.meta["batch"]
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != tab.meta["arithmetic"]:
            raise ValueError("数值策略不同")
        for prior in ("direct75_120", "direct75_20"):
            selected = [m for m in NAMES if (m == "direct120") == (prior == "direct75_120")]
            chain = s.Purifier(*p.base.audited(cfg, prior, dev)).eval()
            for name in selected:
                path, stamp = target(meta, name)
                if not path.with_suffix(".json").exists():
                    images, stats = [], defaultdict(list)
                    for j, i in enumerate(range(0, len(chips), batch)):
                        slc = slice(i, i+batch)
                        x, clean = groups[GROUP][slc].to(dev), chips.clean[slc].to(dev)
                        torch.cuda.manual_seed(tab.seed+j)
                        y = predict(chain, x, torch.randn_like(x), name)
                        values = p.ev.stats(y, clean, x, nets)
                        images.append(y.cpu())
                        for k, v in values.items():
                            stats[k].append(v.cpu())
                    rec = dict(output=torch.cat(images), scores={k: torch.cat(v) for k, v in stats.items()})
                    p.ev.cross.stamped_save(path, rec, stamp)
                row = p.ev.cross.cached(path, stamp)
                info = p.ev.summarize(row["scores"], tab.labels, VIT)
                print(name, info["origin"], info["resnet18"], info["others"], info["rmse"], flush=True)
                if name == "raw" and info["origin"] != archives[GROUP]["cache_correct"]:
                    raise ValueError("缓存读数不匹配")
            del chain


def report(tab):
    DOC.mkdir(exist_ok=True, parents=True)
    meta = p.base.read_json(FOLDER/"protocol.json")
    raw_vit = p.ev.cross.cached(*target(meta, "raw"))
    if (meta != identity(tab, meta["archive"], raw_vit["output"])
            or meta["archive"]["reader"] != tab.meta["readers"][VIT]
            or meta["archive"]["attack"] != tab.old["archives"][tab.groups[1]]["attack"]):
        raise ValueError("版本变化")
    clean = tab.load("raw", "clean")
    truth = clean["output"]
    weights = rep.bootstrap(tab.labels.numpy())
    cases, summary, pairs, directions = [], [], [], []
    for source in (RES, VIT):
        data = {}
        for name in NAMES:
            item = (p.ev.cross.cached(*target(meta, name)) if source == VIT
                    else reference(tab, name, tab.groups[1]))
            if name == "raw":
                raw = item
                delta = rep.flat(raw["output"]-truth)
                valid = delta.square().sum(1) > 1.e-12
            obs = item["scores"]
            predicted = torch.stack([obs[k] for k in rep.READERS])
            correct = predicted.eq(tab.labels)
            rates = {k: correct[i].double().numpy() for i, k in enumerate(rep.READERS)}
            others = np.stack([v for k, v in rates.items() if k != source]).mean(0)
            data[name] = dict(accuracy=rates[source], others=others, **{k: obs[k].numpy() for k in rep.QUALITY})
            norm = (raw["scores"][source] != tab.labels) & (clean["scores"][source] == tab.labels)
            recovered = norm & obs[source].eq(tab.labels)
            success = recovered & (obs["rmse"] < raw["scores"]["rmse"])
            at_once = success & (obs["ssim"] > raw["scores"]["ssim"]) & (obs["edge_cos"] > raw["scores"]["edge_cos"]) & (
                obs["bright_iou"] > raw["scores"]["bright_iou"])
            clean_pred = reference(tab, name, "clean")["scores"][source]
            summary.append(dict(source=source, method=name, n=len(tab.labels), **{k: int(v.sum()) for k, v in rates.items()},
                correct=int(rates[source].sum()), clean=int(clean_pred.eq(tab.labels).sum()),
                clean_broken=int(((clean_pred != tab.labels) & clean["scores"][source].eq(tab.labels)).sum()),
                eligible=int(norm.sum()), recovered=int(recovered.sum()), recovered_rmse=int(success.sum()),
                recovered_all=int(at_once.sum()), **{k: v.astype(float).mean() for k, v in data[name].items()}))
            if name == "probe_one":
                axis = rep.flat(item["output"]-raw["output"])
                cosine = torch.nn.functional.cosine_similarity(axis, delta)
                directions.append(dict(source=source, n=int(valid.sum()), component="even_low",
                    cosine=float(cosine[valid].mean()), input_rms=float(255*delta.square().mean(1).sqrt().mean()),
                    residual_rms=float(255*axis.square().mean(1).sqrt().mean())))
            for j, target_label in enumerate(tab.labels.tolist()):
                cases.append(dict(source=source, method=name, index=j, label=target_label,
                    predictions="|".join(map(str, predicted[:, j].tolist())),
                    **{k: float(obs[k][j]) for k in rep.QUALITY}))
        for left in ("positive", "dark_noise"):
            for right in METHODS:
                if left == right:
                    continue
                stats = rep.paired(rep.combine([data[left]]), rep.combine([data[right]]), weights)
                pairs.append(dict(source=source, left=left, right=right, n_ids=len(tab.labels), **stats))
    for key, rows in [("summary", summary), ("paired", pairs), ("effects", directions), ("per_image", cases)]:
        rep.save(DOC/(key+".csv"), rows)
    atomic_json(DOC/"protocol.json", dict(exploratory=True, identity=meta, protocol_sha256=json_hash(meta),
        reader_order=list(rep.READERS), id_mapping="../test/protocol.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tab = rep.Table("test")
    if not args.report_only:
        collect(tab)
    report(tab)
