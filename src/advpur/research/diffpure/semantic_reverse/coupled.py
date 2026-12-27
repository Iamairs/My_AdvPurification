"""Two antithetic states share each clean prediction in a complete deterministic DDIM chain."""
import math

import torch

from . import conditional, power


def consensus(plus, minus, preserve):
    if plus.shape != minus.shape or plus.size(-1) % 2:
        raise ValueError("Two registered predictions of even width required")
    mean = .5*(plus+minus)
    if not preserve:
        return mean
    m, d = torch.fft.rfft2(torch.cat((mean, .5*(plus-minus)), dim=0).double(), norm="ortho").chunk(2)
    amplitude = torch.linalg.vector_norm(torch.stack((m.abs(), d.abs())), dim=0)
    return power.combine(amplitude, m).to(plus).clamp(0, 1)


def reverse(purifier, image, noise, preserve=True, trace=None):
    if (purifier.sampler != "ddim" or purifier.steps != 20 or purifier.rounds != 1
            or purifier.sampling.get("ddim_eta", 0) != 0 or image.shape != noise.shape
            or image.ndim != 4 or image.size(1) != 1):
        raise ValueError("Expected registered grayscale DDIM-20 observations")
    process = purifier.process
    grid = conditional.times(purifier.noise_steps)
    first = torch.full((len(image),), grid[0], dtype=torch.long, device=image.device)
    states = [process.q_sample(image*2-1, first, noise=e) for e in (noise, -noise)]
    for k, i in enumerate(grid):
        t = torch.full_like(first, i)
        estimates = [(process.p_mean_variance(purifier.noise_model, state, t,
                                             clip_denoised=True)["pred_xstart"]+1)*.5 for state in states]
        common = consensus(*estimates, preserve)
        if trace is not None:
            trace(k, i, *states, *estimates, common)
        a = float(process.alphas_cumprod[i])
        ap = float(process.alphas_cumprod[grid[k+1]]) if k+1 < len(grid) else 1.
        predictions = 2*common-1
        states = [math.sqrt(ap)*predictions+math.sqrt(1-ap)*((state-math.sqrt(a)*predictions)/math.sqrt(1-a))
                  for state in states]
    return ((states[0]+1)*.5).clamp(0, 1)
