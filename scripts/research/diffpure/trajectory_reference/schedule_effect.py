"""Immediate DDIM transfer of a change to the clipped clean prediction, holding x_t fixed."""
import math

import torch

from capture import source, write_rows
from schedule_a import DEST
from advpur.common.models.upstream import guided_package
from advpur.research.diffpure.trajectory_schedule import weights


def main():
    cfg = source()["config"]["diffusion"]["model"]
    _, factory = guided_package()
    process = factory.create_gaussian_diffusion(
        steps=cfg["diffusion_steps"], learn_sigma=cfg["learn_sigma"],
        noise_schedule=cfg["noise_schedule"], timestep_respacing="")
    alphas = process.alphas_cumprod
    times = torch.linspace(0, 179, 20).round().long().flip(0).tolist() + [-1]
    plans = ["B2", "B3", "B4", "B5"]
    rows = []
    for i, (t, prev) in enumerate(zip(times, times[1:])):
        a = float(alphas[t])
        ap = 1. if prev == -1 else float(alphas[prev])
        coeff = math.sqrt(ap) - math.sqrt(a*(1-ap)/(1-a))

        def step(value):
            eps = (.3-math.sqrt(a)*value)/math.sqrt(1-a)
            return math.sqrt(ap)*value + math.sqrt(1-ap)*eps

        assert math.isclose((step(.41)-step(.4))/.01, coeff, abs_tol=1e-12)
        rows.append(dict(step=i+1, t=t, previous=prev, factor=coeff,
                         **{p: weights(p)[i]*coeff for p in plans}))
    write_rows(DEST/"local_effect.csv", rows)
    print("Sum of local bounds (not a bound on the final output):",
          {p: round(sum(r[p] for r in rows), 4) for p in plans})


if __name__ == "__main__":
    main()
