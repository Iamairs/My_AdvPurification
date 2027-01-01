"""检验小幅攻击是否需要强净化，另存尺度与强度变化，全部属于开发。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from dataclasses import asdict

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import path_control as pc, adaptive as a, protocol as p, sampler as s
from scripts.research.local_reliability import report
from scripts.research.local_reliability.adaptive import probe, screen, contrast

PLANS = {k: screen.PLANS[k] for k in ("plain20", "low", "middle40", "middle60", "high")}


@torch.no_grad()
def main():
    tab = report.Table("test")
    dev = p.base.device()
    cfg = p.base.configuration()
    data = p.base.development(cfg)
    nets = p.ev.networks(cfg, data, dev)
    chain = s.Purifier(*p.base.audited(cfg, probe.PRIOR, dev)).eval()
    inputs, previous = contrast.sources(tab, cfg, screen.N)
    meta = p.base.read_json(probe.DOC/"contrast/protocol.json")
    if (meta["archives"] != previous or meta["previous"] != json_hash(tab.meta)
            or any(p.dc.digest([v]) != meta["inputs"][k] for k, v in inputs.items())):
        raise ValueError("小样本输入身份不同")
    rows, summary = [], []
    batch = tab.meta["batch"]
    start = time.monotonic()
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != tab.meta["arithmetic"]:
            raise ValueError("数值策略变化")
        for group in ("pgd4", "vit4"):
            for j, i in enumerate(range(0, screen.N, batch)):
                idx = slice(i, i+batch)
                y, clean = (inputs[name][idx].to(dev) for name in (group, "clean"))
                torch.cuda.manual_seed(tab.seed+j)
                z = torch.randn_like(y)
                obs = a.observe(chain, y, z)
                outputs = {"raw": y}
                outputs.update({name: pc.run(chain, y, z, spec, obs=obs) for name, spec in PLANS.items()})
                for name, image in outputs.items():
                    stats = p.ev.stats(image, clean, y, nets)
                    stat = {k: v.cpu() for k, v in stats.items()}
                    for h in range(len(y)):
                        rows.append(dict(group=group, method=name, index=i+h, label=int(tab.labels[i+h]),
                                    predictions="|".join(str(int(stat[k][h])) for k in report.READERS),
                                    **{k: float(stat[k][h]) for k in report.QUALITY}))
            for name in ("raw", *PLANS):
                part = [r for r in rows if r["group"] == group and r["method"] == name]
                line = dict(group=group, method=name, n=len(part),
                            **{k: sum(int(r["predictions"].split("|")[h]) == r["label"] for r in part)
                               for h, k in enumerate(report.READERS)},
                            **{k: sum(r[k] for r in part)/len(part) for k in report.QUALITY})
                summary.append(line)
                print(group, name, line["resnet18"], line["vit_tiny_patch16"], round(line["rmse"], 2),
                      round(time.monotonic()-start, 1), "s", flush=True)
    folder = probe.DOC/"weak"
    report.save(folder/"per_image.csv", rows)
    report.save(folder/"summary.csv", summary)
    atomic_json(folder/"protocol.json", dict(contrast=json_hash(meta), plans={k: asdict(v) for k, v in PLANS.items()},
                readers=list(report.READERS), seed=tab.seed, exploratory=True,
                code=p.dc.code_hashes(__file__, pc.__file__, s.__file__, a.__file__, contrast.__file__)))


if __name__ == "__main__":
    main()
