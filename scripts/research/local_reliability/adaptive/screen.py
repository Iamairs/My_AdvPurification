"""仅在旧实验判读过的前 40 个 ID 上比较时间档与低噪引导。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from dataclasses import asdict
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import path_control as pc, adaptive as a, protocol as p, sampler as s
from scripts.research.local_reliability import report, strength
from scripts.research.local_reliability.adaptive import probe

N = 40
PLANS = {
    "plain20": pc.PathSpec(20, scale=0.),
    "low": pc.PathSpec(20),
    "middle40": pc.PathSpec(40),
    "middle60": pc.PathSpec(60),
    "middle80": pc.PathSpec(80),
    "high": pc.PathSpec(120),
    "low_pos6": pc.PathSpec(20, 6),
    "low_even6": pc.PathSpec(20, 6, 0.),
    "low_pos12": pc.PathSpec(20, 12),
    "low_even12": pc.PathSpec(20, 12, 0.),
    "mid_even12": pc.PathSpec(60, 12, 0.),
    "high_even12": pc.PathSpec(120, 12, 0.),
}


@torch.no_grad()
def main():
    tab = report.Table("test")
    cfg = p.base.configuration()
    data = p.base.development(cfg)
    dev = p.base.device()
    chain = s.Purifier(*p.base.audited(cfg, probe.PRIOR, dev)).eval()
    nets = p.ev.networks(cfg, data, dev)
    group_keys = ["clean", "pgd", "vit_pgd"]
    rows, summary = [], []
    start = time.monotonic()
    meta = dict(prior=probe.PRIOR, protocol=json_hash(strength.identity(tab)),
                first=json_hash(tab.meta), ids=tab.meta["ids"][:N], seed=tab.seed, batch=tab.meta["batch"],
                plans={name: asdict(spec) for name, spec in PLANS.items()}, groups=group_keys,
                readers=list(report.READERS), exploratory=True,
                code=p.dc.code_hashes(__file__, a.__file__, s.__file__, pc.__file__, strength.__file__))
    normal = tab.load("raw", "clean")["output"][:N]
    batch = tab.meta["batch"]
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != tab.meta["arithmetic"] or N % batch:
            raise ValueError("精度或样本数变化")
        for group in group_keys:
            images = strength.record(tab, "raw", group)["output"][:N]
            totals = {name: [] for name in PLANS}
            earlier = {name: strength.record(tab, ref, group)["output"][:N] for name, ref in
                       [("low", "wide_positive"), ("high", "wide120"), ("plain20", "sibling_plain")]}
            for j, i in enumerate(range(0, N, batch)):
                idx = slice(i, i+batch)
                y = images[idx].to(dev)
                truth = normal[idx].to(dev)
                torch.cuda.manual_seed(tab.seed+j)
                z = torch.randn_like(y)
                obs = {t: a.observe(chain, y, z, t) for t in (1, 6, 12)}
                for name, spec in PLANS.items():
                    out = pc.run(chain, y, z, spec, obs=obs[spec.probe])
                    if name in earlier:
                        torch.testing.assert_close(out.cpu(), earlier[name][idx], rtol=0, atol=5.e-6)
                    stats = p.ev.stats(out, truth, y, nets)
                    totals[name].append({k: v.cpu() for k, v in stats.items()})
                print(group, i+len(y), "/", N, round(time.monotonic()-start, 1), "s", flush=True)
            for name in PLANS:
                stat = {k: torch.cat([v[k] for v in totals[name]]) for k in totals[name][0]}
                for j in range(N):
                    rows.append(dict(group=group, method=name, index=j, label=int(tab.labels[j]),
                                predictions="|".join(str(int(stat[k][j])) for k in report.READERS),
                                **{k: float(stat[k][j]) for k in report.QUALITY}))
                line = dict(group=group, method=name, n=N, **{k: int(stat[k].eq(tab.labels[:N]).sum())
                            for k in report.READERS}, **{k: float(stat[k].double().mean()) for k in report.QUALITY})
                summary.append(line)
                print(group, name, line["resnet18"], line["vit_tiny_patch16"], round(line["rmse"], 2))
    folder = probe.DOC/"screen"
    report.save(folder/"per_image.csv", rows)
    report.save(folder/"summary.csv", summary)
    atomic_json(folder/"protocol.json", meta)


if __name__ == "__main__":
    main()
