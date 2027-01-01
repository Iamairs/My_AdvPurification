"""仅复查历史的 40 个开发原片，不改变已冻结的留出实验。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.research.local_reliability import adaptive, consensus, moment_restore as m
from advpur.research.local_reliability import sampler as s, shrinkage, texture_direction as d
from scripts.research.local_reliability.adaptive import paired


def experiment(chain, y, z):
    low = adaptive.observe(chain, y, z, 1)
    other = adaptive.observe(chain, y, z, 12)
    pos, neg = consensus.paired_outputs(chain, y, z, low, 120)
    v = m.measure(pos, neg)
    power = v.var+v.lost
    preview = {"input": y, "probe1": (y+low.even).clamp(0, 1),
               "probe12": (y+other.even).clamp(0, 1), "center": v.center}
    outs = dict(raw=y, high=pos, local=shrinkage.texture(v, shrinkage.weight(v, "negative")),
                contrast=v.restored(), first1=preview["probe1"], first12=preview["probe12"])
    for key, ref in preview.items():
        outs["direction_"+key] = d.project(ref, v.mu, power)
        if key != "center":
            mu, var = m.moments(ref, 5)
            outs["moments_"+key] = d.project(v.center, mu, var)
            outs["mean_"+key] = d.project(v.center, mu, power)
            outs["sd_"+key] = d.project(v.center, v.mu, var)
    outs["rolled"] = d.project(s.shifted(y), v.mu, power)
    outs["gaussian"] = d.project(z, v.mu, power)
    return outs


if __name__ == "__main__":
    paired.collect(experiment, "direction", dict(level=120, window=5, probes=[1,12],
                   scope="post-holdout mechanism check, prior 40 development IDs only"),
                   [__file__, d.__file__, m.__file__, shrinkage.__file__])
