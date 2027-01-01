"""保留一份轨迹局部变化或局部方差的归因对照。仅用于开发。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.research.local_reliability import adaptive as a, consensus as co, path_control as pc, sampler as s
from scripts.research.local_reliability.adaptive import paired


def maintain(center, source, width=5):
    """匹配输入参照的局部一、二阶矩，不用干净图。"""
    def moments(x):
        mu = s.local_avg(x, width)
        sd = (s.local_avg(x.square(), width)-mu.square()).clamp_min(1.e-8).sqrt()
        return mu, sd

    mu, sd = moments(center)
    u, v = moments(source)
    return (u+(center-mu)*v/sd).clamp(0, 1)


def experiment(chain, y, z):
    obs = a.observe(chain, y, z)
    pos, neg = co.paired_outputs(chain, y, z, obs)
    mean = (pos+neg)*.5
    half = (pos-neg)*.5
    low = pc.run(chain, y, z, pc.PathSpec(20), obs=obs)
    guidance = (y+obs.even).clamp(0, 1)

    def select(anchor):
        return torch.where((anchor-mean)*half > 0, pos, neg)

    return dict(high=pos, mean=mean, mean_power=((pos.square()+neg.square())*.5).sqrt(),
                choose_input=select(y), choose_probe=select(guidance), choose_low=select(low),
                choose_noise=torch.where(z.roll(64, -1) > 0, pos, neg),
                mean_match_high=maintain(mean, pos), mean_match_input=maintain(mean, y),
                high_match_input=maintain(pos, y), high_match_low=maintain(pos, low),
                mean_match_low=maintain(mean, low))


if __name__ == "__main__":
    paired.collect(experiment, "texture", dict(level=120, low=20, window=5),
                   [__file__, pc.__file__])
