"""对同一个 direct75_120 检验起点 20/120 与固定正向引导，双来源 PGD-20。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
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
from advpur.research.local_reliability import protocol as p, sampler as s
from scripts.research.local_reliability import report as rep, source_check as prior, transfer

DOC = p.DOC/"results/strength"
FOLDER = p.resolve_path("outputs/local_reliability/strength_v1")
LABELS = {prior.RES: "pgd", prior.VIT: "vit_pgd"}
PLAN = s.Plan(prior="direct75_120", level=120, reference="positive", field="uniform")
SHORT = replace(PLAN, level=20)
PLANS = {"sibling_plain": replace(SHORT, stage="plain"), "wide_positive": SHORT,
         "direct120": replace(PLAN, stage="plain"), "wide120": PLAN}


def identity(tab):
    ref = p.base.read_json(prior.FOLDER/"protocol.json")
    if (ref["cohort"] != json_hash(tab.meta) or ref["ids"] != json_hash(tab.meta["ids"])
            or ref["archive"]["reader"] != tab.meta["readers"][prior.VIT]):
        raise ValueError("源攻击或原片不匹配")
    return dict(source_check=json_hash(ref), first=json_hash(tab.meta), readers=list(rep.READERS),
                plans={name: asdict(plan) for name, plan in PLANS.items()},
                seed=tab.seed, groups=list(LABELS.values()), clean=True, batch=tab.meta["batch"],
                code=p.dc.code_hashes(__file__, prior.__file__, rep.__file__, s.__file__))


def target(tab, name, group):
    path = FOLDER/(name+"__"+group+".pt")
    return path, dict(protocol=json_hash(identity(tab)), name=name, group=group)


def record(tab, name, group):
    if group == "vit_pgd" and name in prior.NAMES:
        meta = p.base.read_json(prior.FOLDER/"protocol.json")
        return p.ev.cross.cached(*prior.target(meta, name))
    if name == "wide120" or group == "vit_pgd":
        return p.ev.cross.cached(*target(tab, name, group))
    key = "clean" if group == "clean" else tab.groups[1]
    if name == "wide_positive":
        return transfer.read(tab, name, key)
    return tab.load(name, key)


@torch.no_grad()
def run(tab):
    dev = p.base.device()
    cfg = p.base.configuration()
    data = p.base.development(cfg)
    if p.base.identity(cfg, data) != tab.meta["resources"]:
        raise ValueError("资源不匹配")
    nets = p.ev.networks(cfg, data, dev)
    net = s.Purifier(*p.base.audited(cfg, PLAN.prior, dev)).eval()
    p.bind(FOLDER, identity(tab))
    clean = record(tab, "raw", "clean")["output"]
    batch = tab.meta["batch"]
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != tab.meta["arithmetic"]:
            raise ValueError("计算策略发生变化")
        for group in ("clean", *LABELS.values()):
            obs = record(tab, "raw", group)["output"]
            for name, plan in PLANS.items():
                if name != "wide120" and (group != "vit_pgd" or name == "direct120"):
                    continue
                file, stamp = target(tab, name, group)
                if file.with_suffix(".json").exists():
                    p.ev.cross.cached(file, stamp)
                    continue
                pieces, values = [], defaultdict(list)
                for j, i in enumerate(range(0, len(obs), batch)):
                    slc = slice(i, i+batch)
                    x = obs[slc].to(dev)
                    torch.cuda.manual_seed(tab.seed+j)
                    z = torch.randn_like(x)
                    out = net(x, z, plan)
                    if j == 0:
                        plain = net(x, z, PLANS["direct120"])
                        torch.testing.assert_close(plain.cpu(), record(tab, "direct120", group)["output"][slc],
                                                   atol=0., rtol=0.)
                        if group == "pgd":
                            check = net(x, z, SHORT)
                            torch.testing.assert_close(check.cpu(), record(tab, "wide_positive", group)["output"][slc],
                                                       atol=5.e-6, rtol=0.)
                    scores = p.ev.stats(out, clean[slc].to(dev), x, nets)
                    pieces.append(out.cpu())
                    for k, v in scores.items():
                        values[k].append(v.cpu())
                row = dict(output=torch.cat(pieces), scores={k: torch.cat(v) for k, v in values.items()})
                p.ev.cross.stamped_save(file, row, stamp)
                print(group, name, int(row["scores"][prior.RES].eq(tab.labels).sum()),
                      int(row["scores"][prior.VIT].eq(tab.labels).sum()), float(row["scores"]["rmse"].mean()))


def archive(tab):
    DOC.mkdir(exist_ok=True, parents=True)
    meta = identity(tab)
    if p.base.read_json(FOLDER/"protocol.json") != meta:
        raise ValueError("缓存身份错误")
    summary, pairs, cases = [], [], []
    weights = rep.bootstrap(tab.labels.numpy())
    clean = record(tab, "raw", "clean")
    for source, group in LABELS.items():
        raw = record(tab, "raw", group)
        data = {}
        for name in (*PLANS, "positive"):
            normal, out = record(tab, name, "clean"), record(tab, name, group)
            predicted = torch.stack([out["scores"][k] for k in rep.READERS])
            correct = predicted.eq(tab.labels)
            others = np.stack([row.numpy() for row, k in zip(correct, rep.READERS) if k != source])
            good = out["scores"][source].eq(tab.labels)
            clean_good = clean["scores"][source].eq(tab.labels)
            norm_good = normal["scores"][source].eq(tab.labels)
            metrics = dict(accuracy=good.double().numpy(), others=others.mean(0),
                           **{k: out["scores"][k].double().numpy() for k in rep.QUALITY})
            data[name] = metrics
            delta = raw["output"]-clean["output"]
            residue = rep.projection(out["output"]-normal["output"], delta)
            summary.append(dict(source=source, name=name, n=len(tab.labels), correct=int(good.sum()),
                    clean=int(norm_good.sum()), broken=int((clean_good & ~norm_good).sum()),
                    recovered=int((clean_good & good & raw["scores"][source].ne(tab.labels)).sum()),
                    projection=float(residue.nanmean()), **{k: int(v.sum()) for k, v in zip(rep.READERS, correct)},
                    **{k: float(v.mean()) for k, v in metrics.items()}))
            for i, label in enumerate(tab.labels.tolist()):
                cases.append(dict(source=source, name=name, index=i, label=label,
                    predictions="|".join(map(str, predicted[:, i].tolist())),
                    clean_predictions="|".join(str(int(normal["scores"][k][i])) for k in rep.READERS),
                    projection=float(residue[i]), **{k: metrics[k][i] for k in rep.QUALITY}))
        for a, b in [("wide120", "direct120"), ("wide_positive", "sibling_plain"),
                     ("wide120", "wide_positive"), ("direct120", "sibling_plain"), ("wide120", "positive")]:
            stat = rep.paired(rep.combine([data[a]]), rep.combine([data[b]]), weights)
            pairs.append(dict(source=source, left=a, right=b, n_ids=len(tab.labels), **stat))
    for name, table in [("summary", summary), ("paired", pairs), ("per_image", cases)]:
        rep.save(DOC/(name+".csv"), table)
    atomic_json(DOC/"protocol.json", dict(identity=meta, protocol_sha256=json_hash(meta), exploratory=True,
                earlier="../source_check/protocol.json", id_mapping="../test/protocol.json",
                replay_batch=tab.meta["batch"], plain_tolerance=0., positive20_tolerance=5.e-6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    opt = parser.parse_args()
    tab = rep.Table("test")
    torch.set_num_threads(2)
    if not opt.report_only:
        run(tab)
    archive(tab)
