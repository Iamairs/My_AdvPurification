"""比较整图幅度、局部亮度、频带能量及高斯风险差。仅开发原片。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import adaptive as a, balance, residual_scales as bands, protocol as p, sampler as s
from scripts.research.local_reliability import report
from scripts.research.local_reliability.adaptive import contrast, evidence, probe


def features(obs, y, z, sigma):
    return dict(stable=(a.rms(obs.even)*255)[:, None],
                light=bands.contrast(obs.even, y), bands=bands.spectral(obs.even),
                observed=bands.spectral(y), excess=bands.balance(obs, z, sigma))


def deviation(x, raw):
    """仅用开发干净图确定特征中心、协方差和经验界限。"""
    if x.shape[1] == 1:
        return raw[:, 0]
    mu = x.mean(0)
    prec = np.linalg.inv(np.cov(x.T))
    return np.sqrt(np.einsum("bi,ij,bj->b", raw-mu, prec, raw-mu))


@torch.no_grad()
def main():
    dev = p.base.device()
    tab = report.Table("test")
    pilot = report.Table("pilot")
    cfg = p.base.configuration()
    chain = s.Purifier(*p.base.audited(cfg, probe.PRIOR, dev)).eval()
    inputs, archive = contrast.sources(tab, cfg, 40)
    inputs["calibration"] = pilot.load("raw", "clean")["output"]
    parent = p.base.read_json(probe.DOC/"contrast/protocol.json")
    if (parent["archives"] != archive or parent["previous"] != json_hash(tab.meta)
            or any(p.dc.digest([v]) != parent["inputs"][k] for k, v in inputs.items())):
        raise ValueError("原片或版本已改变")
    # 舍入对照只用于检查数值表示的影响，所有主结果仍使用浮点缓存。
    for key in ("pgd4", "vit4"):
        inputs[key+"_round"] = torch.round(inputs[key]*255)/255
    batch = tab.meta["batch"]
    index = 12
    sigma = balance.sigma(chain, index)
    series, rows, conditions = {}, [], []
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != tab.meta["arithmetic"]:
            raise ValueError("数值策略不一致")
        for key, images in inputs.items():
            seed = pilot.seed if key == "calibration" else tab.seed
            chunks = []
            for j, i in enumerate(range(0, len(images), batch)):
                y = images[i:i+batch].to(dev)
                torch.cuda.manual_seed(seed+j)
                z = torch.randn_like(y)
                chunks.append(features(a.observe(chain, y, z, index), y, z, sigma))
            series[key] = {name: torch.cat([r[name] for r in chunks]).double().cpu().numpy() for name in chunks[0]}
    for group, item in series.items():
        detail = [dict(group=group, index=i) for i in range(len(inputs[group]))]
        for name, vals in item.items():
            ref = series["calibration"][name]
            cutoff = np.quantile(deviation(ref, ref), .99)
            score = deviation(ref, vals)
            conditions.append(dict(group=group, feature=name, n=len(vals), above=int((score > cutoff).sum()),
                                   median=np.median(score), threshold=cutoff))
            for i, record in enumerate(detail):
                for k, v in enumerate(vals[i]):
                    record[f"{name}_{k}"] = v
                record[name] = score[i]
        rows.extend(detail)
        print(group, {r["feature"]: r["above"] for r in conditions if r["group"] == group})
    folder = probe.DOC/"scales"
    folder.mkdir(exist_ok=True)
    evidence.save(folder/"measurements.csv", rows)
    evidence.save(folder/"summary.csv", conditions)
    atomic_json(folder/"protocol.json", dict(contrast=json_hash(parent), index=index, quantile=.99,
                code=p.dc.code_hashes(__file__, bands.__file__, balance.__file__, a.__file__, s.__file__)))


if __name__ == "__main__":
    main()
