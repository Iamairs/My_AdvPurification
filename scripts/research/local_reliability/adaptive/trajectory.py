"""已判读的 40 个开发原片，方向来自中间干净估计或由输入直接正负加噪所得。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.research.local_reliability import adaptive, moment_restore as m
from advpur.research.local_reliability import texture_direction as d, trajectory_texture as tr
from scripts.research.local_reliability.adaptive import paired


TIMES = [119,63,38,19,6,0]


def experiment(chain, y, z):
    low = adaptive.observe(chain, y, z, 1)
    plus, minus, snapshots = tr.intermediate(chain, y, z, low, TIMES)
    v = m.measure(plus, minus)
    var1 = m.moments((y+low.even).clamp(0, 1), 5)[1]
    outs = dict(high=plus, contrast=v.restored())
    for t in TIMES:
        estimates = dict(path=snapshots[t],
                         direct=(y+adaptive.observe(chain, y, z, t).even).clamp(0, 1))
        if t != TIMES[0]:
            estimates["restart"] = tr.restart(chain, y, z, low, t)
        for k, image in estimates.items():
            outs[f"{k}_{t}_terminal"] = d.project(image, v.mu, v.var+v.lost)
            outs[f"{k}_{t}_probe1"] = d.project(image, v.mu, var1)
    return outs


if __name__ == "__main__":
    paired.collect(experiment, "trajectory", dict(level=120, window=5, times=TIMES,
                   scope="post-holdout, prior 40 development IDs only"),
                   [__file__, d.__file__, m.__file__, tr.__file__])
