"""同一模型的正负轨迹在反向中间共享干净估计，仅用已有开发原片。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import consensus as co, adaptive as a, protocol as p, sampler as s
from scripts.research.local_reliability import report, strength
from scripts.research.local_reliability.adaptive import probe, contrast

CUTS = [-1, 0, 6, 13, 19, 38, 63]


def experiment(chain, y, z):
    obs = a.observe(chain, y, z)
    pos, neg = co.paired_outputs(chain, y, z, obs)
    paths = co.branches(chain, y, z, CUTS, probe=obs)
    return dict(high=pos, mirror=neg, mean=.5*(pos+neg), partial=.75*pos+.25*neg,
                **{f"shared_{t}": paths[t] for t in CUTS})


@torch.no_grad()
def collect(method, name, spec, code, groups=None):
    tab = report.Table("test")
    dev = p.base.device()
    cfg = p.base.configuration()
    nets = p.ev.networks(cfg, p.base.development(cfg), dev)
    chain = s.Purifier(*p.base.audited(cfg, probe.PRIOR, dev)).eval()
    inputs, archive = contrast.sources(tab, cfg, 40)
    parent = p.base.read_json(probe.DOC/"contrast/protocol.json")
    if (parent["archives"] != archive or parent["previous"] != json_hash(tab.meta)
            or any(p.dc.digest([v]) != parent["inputs"][k] for k, v in inputs.items())):
        raise ValueError("开发原片改变")
    batch = tab.meta["batch"]
    rows, summary = [], []
    start = time.monotonic()
    groups = list(inputs) if groups is None else groups
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != tab.meta["arithmetic"]:
            raise ValueError("数值策略改变")
        for group in groups:
            images = inputs[group]
            reference = None
            if group in ("clean", "pgd", "vit_pgd"):
                reference = strength.record(tab, "wide120", group)["output"]
            for j, i in enumerate(range(0, len(images), batch)):
                idx = slice(i, i+batch)
                y, clean = (inputs[g][idx].to(dev) for g in (group, "clean"))
                torch.cuda.manual_seed(tab.seed+j)
                z = torch.randn_like(y)
                outputs = method(chain, y, z)
                if reference is not None and "high" in outputs:
                    torch.testing.assert_close(outputs["high"].cpu(), reference[idx], rtol=0, atol=0)
                for key, image in outputs.items():
                    stat = {k: v.cpu() for k, v in p.ev.stats(image, clean, y, nets).items()}
                    for h in range(len(y)):
                        rows.append(dict(group=group, method=key, index=i+h, label=int(tab.labels[i+h]),
                                    predictions="|".join(str(int(stat[k][h])) for k in report.READERS),
                                    **{k: float(stat[k][h]) for k in report.QUALITY}))
            for key in outputs:
                part = [r for r in rows if r["group"] == group and r["method"] == key]
                line = dict(group=group, method=key, n=len(part),
                            **{k: sum(int(r["predictions"].split("|")[h]) == r["label"] for r in part)
                               for h, k in enumerate(report.READERS)},
                            **{k: sum(r[k] for r in part)/len(part) for k in report.QUALITY})
                summary.append(line)
                print(group, key, line["resnet18"], line["vit_tiny_patch16"], round(line["rmse"], 2),
                      round(line["ssim"], 3), round(time.monotonic()-start, 1), "s", flush=True)
    folder = probe.DOC/name
    report.save(folder/"per_image.csv", rows)
    report.save(folder/"summary.csv", summary)
    atomic_json(folder/"protocol.json", dict(contrast=json_hash(parent), spec=spec, groups=groups,
                readers=list(report.READERS), seed=tab.seed, exploratory=True,
                code=p.dc.code_hashes(__file__, co.__file__, a.__file__, s.__file__, *code)))


if __name__ == "__main__":
    collect(experiment, "paired", dict(level=120, cuts=CUTS), [])
