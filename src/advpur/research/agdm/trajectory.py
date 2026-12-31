"""Offline pathwise sensitivity of the final reader margin to individual guidance steps.

Labels enter this analysis after an unconditional trajectory. The quantities here
are not available at deployment and are never used to select an output.
"""
from __future__ import annotations

from dataclasses import replace

import torch
from torch.nn import functional as F

from . import fixed, protocol
from .guidance import Policy, components, schedule, structure
from .reference import observe
from .report import write_csv
from .resources import RECORDS, auxiliary, development, folder, res
from .sampling import DDPM, prior


def margin(scores, y):
    other = scores.masked_fill(F.one_hot(y, scores.shape[1]).bool(), -torch.inf).amax(1)
    return scores.gather(1, y[:, None]).squeeze(1)-other


def sensitivities(sampler, reader, x, y, seed, obs_seed, temp):
    """Differentiate at zero guidance while keeping the entire Gaussian path fixed."""
    states = {}
    def remember(level, state, *_):
        states[level] = state
    leaf = x.detach().requires_grad_(True)
    out = sampler.run(leaf, Policy(scale=0.), seed, trace=remember)
    score = reader(out)
    target = margin(score, y)
    order = range(sampler.plan["levels"], 0, -1)
    # A change to the reverse mean at level t enters state t-1 additively.
    downstream = torch.autograd.grad(target.sum(), [states[i-1] for i in order])
    with torch.no_grad():
        multi = observe(sampler.guide, x, sampler.settings["observation"], obs_seed)
        coarse = structure(x, "both")
        source = multi.prob.argmax(1)
        common = dict(y=y, final=score.argmax(1), margin=target.detach(), reference=source,
                      entropy=multi.reliability("entropy", temp), joint=multi.reliability("joint", temp))
    result = []
    policy = Policy(multi=True, sar="both")
    for t, jac in zip(order, downstream, strict=True):
        z = states[t].detach().requires_grad_(True)
        index = torch.full((len(x),), t-1, device=x.device, dtype=torch.long)
        with torch.no_grad():
            _, logvar, start = sampler.posterior(z, index)
            var = logvar.exp()
            estimate = ((start+1)/2).clamp(0, 1)
            estimated_aux = sampler.guide(estimate).argmax(1)
            estimated_orig = reader(estimate).argmax(1)
        category, feature, sar, logits = components(sampler.guide, z, multi.prob, multi.feature, coarse, policy)
        dc, = torch.autograd.grad(category.sum(), z, retain_graph=True)
        df, = torch.autograd.grad(feature.sum(), z, retain_graph=True)
        ds, = torch.autograd.grad(sar.sum(), z)
        dc, df, ds = (var*dc, var*df, var*sampler.plan["sar_beta"]*ds)
        with torch.no_grad():
            current = logits.argmax(1)
            flat = schedule(t, replace(policy, late=True), sampler.plan)
            fields = dict(current_correct=(current == y).float(), current_agrees=(current == source).float(),
                          x0_aux_correct=(estimated_aux == y).float(), x0_orig_correct=(estimated_orig == y).float(),
                          x0_agrees=(estimated_aux == source).float(),
                          class_feature_cos=F.cosine_similarity(dc.flatten(1), df.flatten(1)),
                          variance=var.flatten(1).mean(1))
            for key, direction in (("class", dc), ("feature", df), ("both", dc+df), ("sar", ds)):
                fields[key+"_norm"] = direction.flatten(1).norm(dim=1)
                fields[key+"_slope"] = (jac*direction).flatten(1).sum(1)
                fields[key+"_cos"] = F.cosine_similarity(jac.flatten(1), direction.flatten(1))
            fields["late_slope"] = fields["both_slope"]*flat
            result.append(fields)
    matrix = {k: torch.stack([v[k] for v in result], 1).detach().cpu() for k in result[0]}
    if any(not torch.isfinite(a).all() for a in matrix.values()):
        raise ValueError("Non-finite trajectory diagnostic")
    return {k: v.detach().cpu() for k, v in common.items()}, matrix


def summarize(source, common, matrix):
    y = common["y"]
    ref_ok = common["reference"] == y
    rows, per_image = [], []
    for label, keep in (("all", torch.ones_like(ref_ok)), ("right", ref_ok), ("wrong", ~ref_ok)):
        if not keep.any():
            continue
        for j in range(matrix["variance"].size(1)):
            row = dict(source=source, ref=label, n=int(keep.sum()), t=matrix["variance"].size(1)-j)
            row.update({k: float(v[keep, j].double().mean()) for k, v in matrix.items()})
            rows.append(row)
    for j in range(len(y)):
        row = dict(source=source, index=j, **{k: v[j].item() for k, v in common.items()})
        row.update({key: float(values[j].double().sum()) for key, values in matrix.items()
                    if key.endswith(("_slope", "_norm"))})
        per_image.append(row)
    return rows, per_image


def run(cfg, device):
    data = development(cfg)
    guide, best = auxiliary(cfg, data, device)
    reader, _ = res.frozen_reader(cfg, data, device)
    unet, process, meta = prior(cfg, device)
    _, temp = fixed.locked(cfg, best, meta)
    settings = cfg["agdm"]
    sampler = DDPM(unet, process, guide, settings)
    test, groups, _, _ = protocol.test_cohort(cfg)
    root = folder(cfg)
    report, images = [], []
    for source in ("clean", "pgd", "fgsm", "autoattack"):
        batch = settings["fixed"]["batch"]
        blocks = []
        reference = res.read_json(root/"fixed_0"/source/"reference.json")["rows"]
        expected = res.read_json(root/"fixed_0"/source/"ddpm.json")["rows"]
        for j, x in enumerate(groups[source].split(batch)):
            dest = root/"trajectory"/source/f"{j:03d}.pt"
            if dest.exists():
                meta, traces = torch.load(dest, map_location="cpu", weights_only=True)
            else:
                y = test.labels[j*batch:(j+1)*batch]
                meta, traces = sensitivities(sampler, reader, x.to(device), y.to(device),
                                             settings["sampling"]["seed"]+j,
                                             settings["observation"]["seed"]+j, temp)
                res.save_tensor(dest, (meta, traces))
            blocks.append((meta, traces))
        def cat(index):
            return {k: torch.cat([b[index][k] for b in blocks]) for k in blocks[0][index]}
        common, matrix = cat(0), cat(1)
        if (common["final"].tolist() != expected["resnet18"] or common["reference"].tolist() != reference["multi"]
                or not torch.equal(common["y"], test.labels)):
            raise ValueError("Trajectory not paired with fixed experiment")
        curves, samples = summarize(source, common, matrix)
        report.extend(curves)
        images.extend(samples)
        print(source, "slope of margin", matrix["both_slope"].sum(1).mean().item(),
              "positive", int((matrix["both_slope"].sum(1) > 0).sum()), flush=True)
    write_csv(RECORDS/"trajectory.csv", report)
    write_csv(RECORDS/"sensitivity.csv", images)
