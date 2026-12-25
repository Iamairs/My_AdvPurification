"""DDIM reference refresh controls. All gradients through the target remain available."""
import math

import torch

from .. import trajectory_reference as tr
from ..layer_guidance import steer
from ..trajectory_schedule import weights
from .regression import select


PLANS = ("endpoint", "late", "flat", "ramp", "ramp_matched", "lag", "post", "live", "replay", "anchor")


def coefficients(pur):
    """Transfer from the current clipped x0 prediction to the next DDIM state."""
    times = torch.linspace(0, 179, 20).round().long().flip(0).tolist()+[-1]
    alphas = pur.process.alphas_cumprod
    result = []
    for t, s in zip(times, times[1:]):
        a, b = float(alphas[t]), float(alphas[s]) if s >= 0 else 1.
        result.append(math.sqrt(b)-math.sqrt(a*(1-b)/(1-a)))
    return result


def levels(pur, mode):
    if mode not in PLANS:
        raise ValueError(f"Unknown strategy {mode}")
    if mode in ("endpoint", "late", "flat"):
        return weights({"endpoint": "B1", "late": "B3", "flat": "B4"}[mode])
    values = weights("B5")
    if mode == "ramp_matched":
        c = coefficients(pur)
        ratio = .3*sum(c)/sum(v*w for v, w in zip(c, values))
        return [v*ratio for v in values]
    return values


def initial(pur, x, noise):
    if (pur.noise_steps, pur.steps, pur.sampler) != (180, 20, "ddim") or pur.sampling.get("ddim_eta", 0):
        raise ValueError("Expected matched DDIM-20 from t=179")
    if x.shape != noise.shape:
        raise ValueError("Incorrect initial noise")
    time = torch.full((len(x),), 179, dtype=torch.long, device=x.device)
    return pur.process.q_sample(2*x-1, time, noise=noise)


def predict(net, head, img):
    return head(select(tr.responses(net, img)[0]))


def original(pur, net, heads, x, noise):
    """Collect all time-specific predictions on an unedited parallel trajectory."""
    targets, first = [], []

    def observe(v):
        image = ((v+1)*.5).clamp(0, 1)
        if not targets:
            first.append(image)
        targets.append(predict(net, heads[len(targets)], image))
        return v

    z = ((pur._reverse(initial(pur, x, noise), denoised_fn=observe)+1)*.5).clamp(0, 1)
    if len(targets) != 20:
        raise ValueError("Wrong number of time steps")
    return z, first[0], targets


def edit(pur, net, heads, x, noise, mode, replay=None):
    """For lag/post/replay, step 1 uses the first raw estimate, steps i>1 use i-1."""
    steps = levels(pur, mode)
    if mode == "replay" and replay is None:
        replay = original(pur, net, heads, x, noise)[2]
    targets = []
    previous = anchor = None
    ones = x.new_ones(len(x))

    def apply(v):
        nonlocal previous, anchor
        i = len(targets)
        img = ((v+1)*.5).clamp(0, 1)
        if i == 0:
            anchor = predict(net, heads[0], img)
            previous = anchor
        now = anchor
        if mode in ("lag", "live", "anchor") and i > 0:
            now = predict(net, heads[i], img)
        if mode == "replay":
            target = replay[max(0, i-1)]
        elif mode == "live":
            target = now
        elif mode == "anchor":
            target = .75*anchor+.25*previous
        elif mode in ("lag", "post"):
            target = previous
        else:
            target = anchor
        targets.append(target)
        if not steps[i]:
            return v
        # The local derivative is taken with respect to the current estimate only.
        # The cloned branch retains the outer gradient through every earlier reference.
        output = steer(net, img.clone(), target, ones, steps[i])
        if i < 19:
            previous = predict(net, heads[i], output) if mode == "post" else now
        return 2*output-1

    z = ((pur._reverse(initial(pur, x, noise), denoised_fn=apply)+1)*.5).clamp(0, 1)
    if len(targets) != 20:
        raise ValueError("Guidance schedule not exhausted")
    if mode == "endpoint":
        for _ in range(4):
            z = steer(net, z, anchor, ones, 1.5)
    return z, targets
