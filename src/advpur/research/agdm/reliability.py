"""Validation-only calibration and diagnostics for stability versus correctness."""
from __future__ import annotations

import math

import torch

from .reference import Observation, observe
from .trades import pgd


def auc(scores, correct):
    """Probability of ranking a random correct example above a random error."""
    values = scores.detach().double().cpu()
    mask = correct.detach().bool().cpu()
    if mask.all() or not mask.any():
        return None
    diff = values[mask, None]-values[~mask][None, :]
    return float(((diff > 0).double()+.5*(diff == 0)).mean())


def assess(obs, y, temp):
    pred = obs.prob.argmax(1)
    good = pred == y
    fields = {"neg_entropy": -obs.entropy, "neg_variance": -obs.variance,
              "similarity": obs.consistency, "maxp": obs.prob.max(1).values,
              "joint": obs.reliability("joint", temp)}
    result = dict(n=len(y), correct=int(good.sum()),
                  rank_auc={k: auc(s, good) for k, s in fields.items()})
    for name, mask in (("right", good), ("wrong", ~good)):
        result[name] = dict(n=int(mask.sum()))
        if mask.any():
            result[name].update({k: float(v[mask].mean()) for k, v in fields.items()})
    rank = torch.argsort(fields["joint"], descending=True)
    result["quartile_errors"] = [int((~good[index]).sum()) for index in rank.tensor_split(4)]
    result["quartile_sizes"] = [len(index) for index in rank.tensor_split(4)]
    return result


@torch.no_grad()
def observations(net, images, cfg, seed, batch, multi):
    parts = [observe(net, x, cfg, seed+i, multi=multi) for i, x in enumerate(images.split(batch))]
    return Observation(*(torch.cat(z) for z in zip(*parts)))


def calibrate(settings, aux, val, device):
    """Only clean and paired PGD validation inputs set the two temperatures."""
    plan = settings["calibration"]
    seed = plan["seed"]
    inputs = {"clean": val.clean.to(device), "pgd": val.observed.to(device)}
    y = val.labels.to(device)
    train = settings["auxiliary"]
    torch.manual_seed(train["validation_seed"])
    inputs["aux_pgd"] = torch.cat([
        pgd(aux, x, target, train, kl=False, steps=train["val_steps"])
        for x, target in zip(inputs["clean"].split(train["batch"]), y.split(train["batch"]), strict=True)
    ])
    obs = {key: observations(aux, x, settings["observation"], seed, 32, True) for key, x in inputs.items()}
    temp = {}
    for field in ("entropy", "variance"):
        sample = torch.cat([getattr(obs[k], field) for k in ("clean", "pgd")])
        # At the validation upper quartile the corresponding single gate is 0.5.
        temp[field] = max(float(torch.quantile(sample, plan["quantile"]))/math.log(2.), 1e-10)
    stats = {key: assess(o, y, temp) for key, o in obs.items()}
    hits = {key: int((aux(x).argmax(1) == y).sum()) for key, x in inputs.items()}
    rng = torch.Generator().manual_seed(seed)
    indices = []
    for label in range(10):
        ids, = torch.where(val.labels == label)
        indices.append(ids[torch.randperm(len(ids), generator=rng)[:plan["per_class"]]])
    select = torch.stack(indices, 1).flatten()
    report = dict(temperature=temp, stats=stats, single_hits=hits, ids=[val.ids[i] for i in select])
    return report, {k: x[select] for k, x in inputs.items()}, y[select]
