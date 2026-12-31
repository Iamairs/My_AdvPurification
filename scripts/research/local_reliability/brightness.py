"""同面积、同噪声流，直接用输入的 5×5 局部平均幅度最低处执行 D&C。"""
from __future__ import annotations

import argparse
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
from advpur.research.local_reliability import protocol as p, sampler as s, refinement as f
from scripts.research.local_reliability import report as rep, diagnosis, follow


PLAN = f.dc.Plan(fraction=.15)
WINDOW = 5


def mask(x):
    return f.dc.select(-s.local_avg(x, WINDOW), PLAN)


def dim_path(model, x):
    with torch.no_grad():
        selected = mask(x)
    return f.dc.sample(model, x, PLAN, selected), selected.bool()


def paths(tab):
    folder = p.resolve_path("outputs/local_reliability/brightness_v1")/tab.split
    meta = dict(first=json_hash(tab.meta), source=json_hash(follow.secondary(tab)[1]), prior="shared",
                fraction=PLAN.fraction, window=WINDOW, rule="smallest local mean",
                code=p.dc.code_hashes(__file__, f.dc.__file__, diagnosis.__file__, rep.__file__))
    return folder, meta


def target(tab, key):
    folder, meta = paths(tab)
    return folder/(key.replace("/", "__")+".pt"), dict(group=key, protocol=json_hash(meta))


@torch.no_grad()
def generate(tab):
    device = p.base.device()
    cfg, data, chips, groups, cohort, _ = p.input_table(tab.split)
    net, _ = p.base.audited(cfg, "shared", device)
    readers = p.ev.networks(cfg, data, device)
    p.bind(*paths(tab))
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != cohort["arithmetic"]:
            raise ValueError("数值策略不同")
        for key, observed in groups.items():
            path, stamp = target(tab, key)
            if path.with_suffix(".json").exists():
                p.ev.cross.cached(path, stamp)
                continue
            images, masks, rows = [], [], []
            batch = tab.meta["batch"]
            for j, i in enumerate(range(0, len(chips), batch)):
                x, clean = [v[i:i+batch].to(device) for v in (observed, chips.clean)]
                torch.cuda.manual_seed(tab.seed+j)
                out, selected = dim_path(net, x)
                values = p.ev.stats(out, clean, x, readers)
                images.append(out.cpu())
                rows.append({k: v.cpu() for k, v in values.items()})
                masks.append(selected.cpu())
                print("dim15", key, f"{i+len(x)}/{len(chips)}", flush=True)
            scores = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
            p.ev.cross.stamped_save(path, dict(output=torch.cat(images), scores=scores, mask=torch.cat(masks)), stamp)
            print(key, int((scores["resnet18"] == tab.labels).sum()), float(scores["ssim"].mean()))


def archive(tab):
    folder, meta = paths(tab)
    if p.base.read_json(folder/"protocol.json") != meta:
        raise ValueError("协议不符")
    dst = p.DOC/"results"/("brightness_"+tab.split)
    dst.mkdir(parents=True, exist_ok=True)
    parts, cases, summary, pairs, regions = {}, [], [], [], []
    raw = {key: tab.load("raw", key) for key in tab.groups}
    ref = {key: follow.read(tab, "response15", key) for key in tab.groups}
    weights = rep.bootstrap(tab.labels.numpy())
    for method in ("dim15", "top15", "response15", "shift_response15", "stable15"):
        records = {}
        for key in tab.groups:
            if method == "dim15":
                rec = p.ev.cross.cached(*target(tab, key))
            elif method == "top15":
                rec = tab.load(method, key)
            else:
                rec = follow.read(tab, method, key)
            records[key] = rec
            item, predictions = rep.scores(tab, rec, raw[key], raw["clean"], records["clean"])
            group = rep.group_name(key)
            parts[method, group] = rep.combine([item])
            summary.append(rep.collapse(method, group, parts[method, group], None))
            m = rec["mask"].bool().flatten(1)
            baseline = ref[key]["mask"].bool().flatten(1)
            if not torch.all(m.sum(1) == int(PLAN.fraction*m.size(1))):
                raise ValueError("掩码面积不同")
            intensity = raw[key]["output"].flatten(1)*255
            if method == "dim15":
                for i, label in enumerate(tab.labels.tolist()):
                    cases.append(dict(variant=method, group=group, index=i, label=label,
                        predictions="|".join(map(str, predictions[:, i].tolist())),
                        **{k: round(float(item[k][i]), 7) for k in rep.QUALITY}))
            if key != "clean":
                meas = diagnosis.measure_regions(method, rec, records["clean"], raw["clean"]["output"],
                                                 raw[key]["output"])
                regions.append(dict(group=group, **meas,
                    overlap_response=diagnosis.avg((m & baseline).sum(1)/(m | baseline).sum(1)),
                    intensity=diagnosis.avg((m*intensity).sum(1)/m.sum(1)),
                    exterior_intensity=diagnosis.avg(((~m)*intensity).sum(1)/(~m).sum(1))))
        attacks = [parts[method, rep.group_name(k)] for k in tab.groups[1:]]
        parts[method, "attack_mean"] = {k: np.concatenate([a[k] for a in attacks]) for k in attacks[0]}
        summary.append(rep.collapse(method, "attack_mean", parts[method, "attack_mean"], None))
    for left in ("response15", "top15"):
        for group in [rep.group_name(k) for k in tab.groups]+["attack_mean"]:
            stat = rep.paired(parts[left, group], parts["dim15", group], weights)
            pairs.append(dict(left=left, right="dim15", group=group, n_ids=len(tab.labels), **stat))
    prior = dst.parent/("additional_"+tab.split)/"summary.csv"
    existing = {(r["variant"], r["group"]): r for r in csv.DictReader(prior.read_text(encoding="utf-8").splitlines())}
    for row in summary:
        if row["variant"] != "dim15":
            refrow = existing[row["variant"], row["group"]]
            assert all(abs(float(refrow[k])-float(row[k])) < 1.e-7 for k in rep.METRICS)
    for name, recs in [("summary", summary), ("paired", pairs), ("regions", regions), ("per_image", cases)]:
        rep.save(dst/(name+".csv"), recs)
    atomic_json(dst/"protocol.json", dict(exploratory=True, identity=meta, protocol_sha256=json_hash(meta),
        earlier=f"../{tab.split}/protocol.json", seed=tab.seed, ids=json_hash(tab.meta["ids"]),
        groups=tab.groups, readers=list(rep.READERS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("pilot", "test"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tab = rep.Table(args.split)
    if not args.report_only:
        generate(tab)
    archive(tab)
