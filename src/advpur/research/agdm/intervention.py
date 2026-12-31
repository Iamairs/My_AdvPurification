"""Validation-only reference substitution with the attacked input and noise held fixed."""
from __future__ import annotations

from dataclasses import replace

import torch

from ...common.artifacts import atomic_json
from . import fixed, protocol
from .guidance import Policy
from .reliability import observations
from .report import write_csv
from .resources import RECORDS, auxiliary, development, folder, res
from .sampling import DDPM, prior
from .trades import pgd


def intervention_policies(scale, peak, chosen):
    """Change the reference on the exact same noisy path. Oracle cases are never deployable."""
    high = Policy(scale=scale, multi=True)
    selected = Policy(scale=peak, late=True, multi=True)
    return {
        "ddpm": Policy(scale=0),
        "agdm": Policy(),
        "high_current_only": replace(high, feature=False),
        "high_observed": high,
        "high_oracle": high,
        "high_control": replace(high, gate=chosen),
        "high_matched": replace(high, gate=chosen),
        "high_random": replace(high, gate=chosen),
        "high_soft": replace(high, category="reference"),
        "high_soft_oracle": replace(high, category="reference"),
        "high_soft_control": replace(high, category="reference", gate=chosen),
        "late": selected,
        "late_control": replace(selected, gate=chosen),
        "late_joint": replace(selected, gate="joint"),
    }


def pressure(cfg, guide, val, device):
    """Use the complete validation split. Select no chips by purification outcomes."""
    plan = cfg["agdm"]["auxiliary"]
    x, y = val.clean.to(device), val.labels.to(device)
    torch.manual_seed(plan["validation_seed"])
    return torch.cat([pgd(guide, z, label, plan, kl=False, steps=plan["val_steps"])
                      for z, label in zip(x.split(plan["batch"]), y.split(plan["batch"]), strict=True)])


def run(cfg, device):
    data = development(cfg)
    val = data["val"]
    net, best = auxiliary(cfg, data, device)
    reader, _ = res.frozen_reader(cfg, data, device)
    unet, process, prior_meta = prior(cfg, device)
    selection, temp = fixed.locked(cfg, best, prior_meta)
    x = pressure(cfg, net, val, device)
    return evaluate(cfg, net, reader, unet, process, selection, temp, val, x, device)


@torch.no_grad()
def evaluate(cfg, net, reader, unet, process, selection, temp, val, x, device):
    settings = cfg["agdm"]
    sampler = DDPM(unet, process, net, settings)
    count, batch = len(val), settings["fixed"]["batch"]
    clean, y = val.clean.to(device), val.labels.to(device)
    seed = settings["calibration"]["seed"]
    refs = observations(net, x, settings["observation"], seed, 32, True)
    oracle = observations(net, clean, settings["observation"], seed, 32, True)
    controls = protocol.gate_controls(refs, temp, selection["control"], seed+9500)
    info = dict(y=y, observed=refs.prob.argmax(1), oracle=oracle.prob.argmax(1),
                aux_single=net(x).argmax(1), original=reader(x).argmax(1),
                reliability=refs.reliability(selection["control"], temp),
                joint=refs.reliability("joint", temp), maxp=refs.prob.max(1).values)
    registered = res.read_json(folder(cfg)/"validation.json")["calibration"]
    if int((info["observed"] == y).sum()) != registered["stats"]["aux_pgd"]["correct"]:
        print("Note: deterministic kernels changed the auxiliary PGD realization", flush=True)
    policies = intervention_policies(selection["constant"], selection["late"], selection["control"])
    result = []
    root = folder(cfg)/"intervention"
    identity = dict(input=res.tensor_digest([x]), seed=seed, batch=batch, selection=selection,
                    reference=res.tensor_digest([refs.prob, oracle.prob]), count=count)
    fixed.archive(root/"protocol.json", identity)
    for j, z in enumerate(x.split(batch)):
        dest = root/f"{j:03d}.json"
        if dest.exists():
            result.extend(res.read_json(dest))
            continue
        sel = slice(j*batch, (j+1)*batch)
        items = {k: v[sel] for k, v in info.items()}
        baseline = None
        for name, p in policies.items():
            custom = name.split("_")[-1]
            gate = controls[custom][sel] if custom in controls else None
            ref = oracle if name.endswith("oracle") else refs
            obs = fixed.slice_observation(ref, sel) if p.multi else None
            out = sampler.run(z, p, seed+7000+j, observation=obs, temperature=temp, gate=gate)
            if not torch.isfinite(out).all():
                raise FloatingPointError("Non-finite substituted trajectory")
            if name == "ddpm":
                baseline = out
            items[name] = reader(out).argmax(1)
            items[name+"_change"] = (out-baseline).square().flatten(1).mean(1).sqrt()*255
        rows = [dict(index=j*batch+i, **{k: v[i].item() for k, v in items.items()}) for i in range(len(z))]
        atomic_json(dest, rows)
        result.extend(rows)
        print(f"reference pairs {len(result)}/{count}", flush=True)
    write_csv(RECORDS/"reference_pairs.csv", result)
    rows = []
    subsets = {
        "all": lambda p: True,
        "both_right": lambda p: p["observed"] == p["oracle"] == p["y"],
        "became_wrong": lambda p: p["observed"] != p["y"] == p["oracle"],
        "wrong": lambda p: p["observed"] != p["y"],
    }
    for tag, keep in subsets.items():
        cases = [p for p in result if keep(p)]
        if not cases:
            continue
        for name in policies:
            flips = [p for p in cases if p["ddpm"] == p["y"] != p[name]]
            rows.append(dict(subset=tag, method=name, n=len(cases),
                             correct=sum(p[name] == p["y"] for p in cases),
                             at_risk=sum(p["ddpm"] == p["y"] for p in cases),
                             damaged=len(flips), damaged_to_ref=sum(p[name] == p["observed"] for p in flips),
                             corrected=sum(p["ddpm"] != p["y"] == p[name] for p in cases),
                             delta_base255=sum(p[name+"_change"] for p in cases)/len(cases)))
    write_csv(RECORDS/"reference_intervention.csv", rows)
