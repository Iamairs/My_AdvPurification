"""开发集诊断。只读历史缓存，观测量与配对真值指标分列，不能用后者做推理。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import adaptive as a, protocol as p, sampler as s
from scripts.research.local_reliability import report, strength


DOC = p.DOC/"adaptive"
PRIOR = "direct75_120"
TIMES = (0, 1, 6, 12)


def raw(tab, name):
    if name == "vit_pgd":
        return strength.record(tab, "raw", name)["output"]
    return tab.load("raw", name)["output"]


@torch.no_grad()
def main():
    dev = p.base.device()
    cfg = p.base.configuration()
    net = s.Purifier(*p.base.audited(cfg, PRIOR, dev)).eval()
    out = DOC/"development"
    meta = dict(prior=PRIOR, times=list(TIMES), cohorts={}, purpose="exploratory, not confirmation",
                code=p.dc.code_hashes(__file__, a.__file__, s.__file__))
    results = []
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        for split in ("pilot", "test"):
            tab = report.Table(split)
            if policy != tab.meta["arithmetic"]:
                raise ValueError("精度条件变化")
            groups = tab.groups + (["vit_pgd"] if split == "test" else [])
            truth = raw(tab, "clean")
            meta["cohorts"][split] = dict(first=json_hash(tab.meta), ids=json_hash(tab.meta["ids"]),
                    seed=tab.seed, batch=tab.meta["batch"], inputs={}, weight=tab.meta["weights"][PRIOR])
            for key in groups:
                inputs = raw(tab, key)
                meta["cohorts"][split]["inputs"][key] = p.dc.digest([inputs])
                batch = tab.meta["batch"]
                for j, i in enumerate(range(0, len(truth), batch)):
                    slc = slice(i, i+batch)
                    y = inputs[slc].to(dev)
                    torch.cuda.manual_seed(tab.seed+j)
                    z = torch.randn_like(y)
                    obs = {t: a.observe(net, y, z, t) for t in TIMES}
                    info = {f"{k}_{t}": v for t in TIMES for k, v in obs[t].features().items()}
                    for t in (0, 6, 12):
                        info[f"cos_1_{t}"] = a.cosine(obs[1].even, obs[t].even)
                    info["zero"] = y.eq(0).float().flatten(1).mean(1)
                    # 以下列用于评估，不作为选择器输入。
                    diff = truth[slc].to(dev)-y
                    info["oracle_rms"] = 255*a.rms(diff)
                    for t in TIMES:
                        info[f"oracle_cos_{t}"] = a.cosine(diff, obs[t].even)
                    values = torch.stack(list(info.values()), dim=1).cpu().tolist()
                    for h, row in enumerate(values):
                        results.append(dict(split=split, group=report.group_name(key), index=i+h,
                                            **dict(zip(info, row, strict=True))))
                group = results[-len(truth):]
                print(split, key, {k: round(sum(row[k] for row in group)/len(group), 4)
                       for k in ("stable_1", "ratio_1", "stable_6", "cos_1_6", "oracle_cos_1")}, flush=True)
    report.save(out/"probes.csv", results)
    atomic_json(out/"protocol.json", meta)


if __name__ == "__main__":
    main()
