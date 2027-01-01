"""检查随机纹理的空间选择和方差约束，包含保留强度匹配的对照。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.research.local_reliability import consensus as co, adaptive as a, moment_restore as m
from advpur.research.local_reliability import shrinkage as shrink, refinement, sampler as s
from scripts.research.local_reliability.adaptive import paired


def controls(pos, neg):
    v = m.measure(pos, neg)
    results = {}
    for kind in ("share", "negative", "power", "std"):
        w = shrink.weight(v, kind)
        results[kind] = shrink.texture(v, w)
        results[kind+"_plain"] = (v.center+w*v.half).clamp(0, 1)
        results[kind+"_opposite"] = shrink.texture(v, -w)
        for control, field in (("uniform", torch.ones_like(w)), ("shift", s.shifted(w))):
            ratio = refinement.norm(w*v.half)/refinement.norm(field*v.half)
            results[kind+"_"+control] = shrink.texture(v, field*ratio)
    return results


def experiment(chain, y, z):
    obs = a.observe(chain, y, z)
    results = {}
    for level in [120, 60]:
        pos, neg = co.paired_outputs(chain, y, z, obs, level)
        if level == 120:
            results["high"] = pos
        results.update({f"{k}_{level}": v for k, v in controls(pos, neg).items()})
    return results


if __name__ == "__main__":
    paired.collect(experiment, "restoration", dict(levels=[120, 60], window=5),
                   [__file__, m.__file__, shrink.__file__, refinement.__file__])
