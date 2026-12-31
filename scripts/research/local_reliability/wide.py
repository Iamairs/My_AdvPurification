"""以固定的 120 档正向引导补齐原始三攻击。前置清单已含干净和 PGD。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import csv
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import protocol as p, sampler as s
from scripts.research.local_reliability import report as rep, strength

OUT = p.resolve_path("outputs/local_reliability/wide_v1")
DOC = p.DOC/"results/wide"


def identity(tab):
    src = strength.identity(tab)
    if src != p.base.read_json(strength.FOLDER/"protocol.json"):
        raise ValueError("起点实验身份改变")
    return dict(first=json_hash(tab.meta), previous=json_hash(src), seed=tab.seed, groups=tab.groups,
                ids=json_hash(tab.meta["ids"]), plan=src["plans"]["wide120"],
                code=p.dc.code_hashes(__file__, strength.__file__, rep.__file__, s.__file__))


def target(meta, key):
    return OUT/(rep.group_name(key)+".pt"), dict(protocol=json_hash(meta), group=key)


def load(tab, key):
    if key in tab.groups[:2]:
        return strength.record(tab, "wide120", rep.group_name(key))
    return p.ev.cross.cached(*target(identity(tab), key))


@torch.no_grad()
def run(tab):
    dev = p.base.device()
    cfg, data, chips, groups, cohort, _ = p.input_table("test")
    nets = p.ev.networks(cfg, data, dev)
    net = s.Purifier(*p.base.audited(cfg, strength.PLAN.prior, dev)).eval()
    meta = identity(tab)
    p.bind(OUT, meta)
    batch = tab.meta["batch"]
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != cohort["arithmetic"]:
            raise ValueError("计算条件发生变化")
        for key in tab.groups:
            imgs, scores = [], defaultdict(list)
            out, stamp = target(meta, key)
            if out.with_suffix(".json").exists():
                continue
            for j, i in enumerate(range(0, len(chips), batch)):
                slc = slice(i, i+batch)
                x, clean = groups[key][slc].to(dev), chips.clean[slc].to(dev)
                torch.cuda.manual_seed(tab.seed+j)
                z = torch.randn_like(x)
                y = net(x, z, strength.PLAN)
                if j == 0:
                    plain = net(x, z, strength.PLANS["direct120"])
                    torch.testing.assert_close(plain.cpu(), tab.load("direct120", key)["output"][slc], atol=0, rtol=0)
                if key in tab.groups[:2]:
                    torch.testing.assert_close(y.cpu(), load(tab, key)["output"][slc], atol=0, rtol=0)
                    print(key, "起点检查的第一批重放通过")
                    break
                metrics = p.ev.stats(y, clean, x, nets)
                imgs.append(y.cpu())
                for k, v in metrics.items():
                    scores[k].append(v.cpu())
            if imgs:
                rec = dict(output=torch.cat(imgs), scores={k: torch.cat(v) for k, v in scores.items()})
                p.ev.cross.stamped_save(out, rec, stamp)
                print(key, int(rec["scores"]["resnet18"].eq(chips.labels).sum()))


def archive(tab):
    meta = identity(tab)
    if meta != p.base.read_json(OUT/"protocol.json"):
        raise ValueError("三攻击记录不匹配")
    DOC.mkdir(parents=True, exist_ok=True)
    summary, cases, pairs, items = [], [], [], {}
    raw = {k: tab.load("raw", k) for k in tab.groups}
    for name in ("direct120", "positive", "wide120"):
        parts = []
        for k in tab.groups:
            rec = load(tab, k) if name == "wide120" else tab.load(name, k)
            if k == "clean":
                normal = rec
            stats, pred = rep.scores(tab, rec, raw[k], raw["clean"], normal)
            parts.append(stats)
            for j, label in enumerate(tab.labels.tolist()):
                cases.append(dict(variant=name, group=rep.group_name(k), index=j, label=label,
                    predictions="|".join(map(str, pred[:, j].tolist())),
                    **{m: float(stats[m][j]) for m in rep.QUALITY}))
        for group, series in [(rep.group_name(k), [v]) for k, v in zip(tab.groups, parts)]+[("attack_mean", parts[1:])]:
            combined = rep.combine(series)
            items[name, group] = combined
            summary.append(rep.collapse(name, group, combined, None))
    weights = rep.bootstrap(tab.labels.numpy())
    for name in ("direct120", "positive"):
        for g in [rep.group_name(k) for k in tab.groups]+["attack_mean"]:
            comparison = rep.paired(items["wide120", g], items[name, g], weights)
            pairs.append(dict(left="wide120", right=name, group=g, n_ids=len(tab.labels), **comparison))
    for row in csv.DictReader((strength.DOC/"summary.csv").read_text(encoding="utf-8").splitlines()):
        if row["source"] == "resnet18" and (row["name"], "pgd") in items:
            expect = items[row["name"], "pgd"]
            if any(abs(float(row[m])-expect[m].mean()) > 1.e-6 for m in rep.METRICS):
                raise ValueError("PGD 重叠结果不同")
    for key, table in [("summary", summary), ("paired", pairs), ("per_image", cases)]:
        rep.save(DOC/(key+".csv"), table)
    atomic_json(DOC/"protocol.json", dict(identity=meta, protocol_sha256=json_hash(meta), exploratory=True,
                readers=list(rep.READERS), earlier="../strength/protocol.json", id_mapping="../test/protocol.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tab = rep.Table("test")
    if not args.report_only:
        run(tab)
    archive(tab)
