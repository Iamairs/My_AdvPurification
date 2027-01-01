"""稳态对比度和符号相关纹理的取舍，仅在开发阶段使用。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.research.local_reliability import consensus as co, adaptive as a, moment_restore as m
from advpur.research.local_reliability import variance_path as vp
from scripts.research.local_reliability.adaptive import paired


def experiment(chain, y, z):
    obs = a.observe(chain, y, z)
    results = {}
    for level in [120, 60, 20]:
        pos, neg = co.paired_outputs(chain, y, z, obs, level)
        if level == 120:
            results["high"] = pos
        for weight, key in [(0., "zero"), (.25, "quarter"), (.5, "half"), (.75, "three_quarters"),
                            (1., "unit"), ("uncertainty", "local")]:
            results[f"{key}_{level}"] = vp.match(pos, neg, weight)
        for weight, key in [(.5, "half"), ("uncertainty", "local")]:
            results[f"{key}_plain_{level}"] = vp.match(pos, neg, weight, project=False)
            results[f"{key}_all_{level}"] = vp.match(pos, neg, weight, mean_mix=True)
    return results


if __name__ == "__main__":
    paired.collect(experiment, "mix", dict(levels=[120, 60, 20], window=5),
                   [__file__, m.__file__, vp.__file__])
