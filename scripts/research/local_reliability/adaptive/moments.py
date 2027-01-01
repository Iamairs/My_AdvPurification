"""开发阶段检查局部均值、局部对比度和等幅控制。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.research.local_reliability import consensus as co, adaptive as a, moment_restore as m
from advpur.research.local_reliability import refinement as ref, sampler as s
from scripts.research.local_reliability.adaptive import paired


def controls(pos, neg):
    info = m.measure(pos, neg)
    mu, var = m.moments(pos, 5)
    center, detail, half = info.center, info.texture, info.half
    change = (info.gain()-1)*detail

    def shift(d):
        return (center+ref.match_energy(d, change)).clamp(0, 1)

    return dict(
        high=pos, mean=center,
        positive_mean=(mu+detail).clamp(0, 1),
        positive_sd=(info.mu+detail*(var/info.var.clamp_min(1.e-8)).sqrt()).clamp(0, 1),
        positive_both=(mu+detail*(var/info.var.clamp_min(1.e-8)).sqrt()).clamp(0, 1),
        symmetric=info.restored(), half_variance=info.restored(.5),
        symmetric3=m.measure(pos, neg, 3).restored(),
        symmetric9=m.measure(pos, neg, 9).restored(),
        symmetric17=m.measure(pos, neg, 17).restored(),
        entire=m.measure(pos, neg, None).restored(),
        uniform_gain=shift(detail), shifted_gain=shift((s.shifted(info.gain())-1)*detail),
        matched_half=shift(half), fixed_gain=(center+(2**.5-1)*detail).clamp(0, 1))


def experiment(chain, y, z):
    obs = a.observe(chain, y, z)
    pos, neg = co.paired_outputs(chain, y, z, obs)
    results = controls(pos, neg)
    for level in (20, 60):
        pos, neg = co.paired_outputs(chain, y, z, obs, level)
        results[f"positive{level}"] = pos
        results[f"mean{level}"] = .5*(pos+neg)
        results[f"symmetric{level}"] = m.measure(pos, neg).restored()
    return results


if __name__ == "__main__":
    paired.collect(experiment, "moments", dict(levels=[120, 20, 60], windows=[3, 5, 9, 17]),
                   [__file__, m.__file__, ref.__file__])
