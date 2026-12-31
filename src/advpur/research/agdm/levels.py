"""Post-hoc matched high-noise study. Frozen auxiliary, reference temperatures and input IDs."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace

import numpy as np
import torch

from ...common.artifacts import atomic_json, file_hash, json_hash
from . import fixed, metrics, protocol
from .guidance import Policy
from .reliability import observations
from .report import FIDELITY, READERS, SOURCES, columns, difference, paired, write_csv
from .resources import RECORDS, auxiliary, development, folder, res
from .sampling import DDPM, prior


def design(cfg, selection, levels):
    """Keep the half-way sigmoid and its width as fractions of the full schedule."""
    settings = deepcopy(cfg["agdm"])
    original = settings["sampling"]
    ratio = levels/original["levels"]
    original.update(levels=levels, t_gate=original["t_gate"]*ratio, tau=original["tau"]*ratio)
    s = selection["constant"]
    high = Policy(scale=s, multi=True, late=True)
    gated = replace(high, gate=selection["control"])
    bank = dict(ddpm=Policy(scale=0.), agdm=Policy(), adapted=Policy(scale=s),
                adapted_no_feature=Policy(scale=s, feature=False),
                adapted_no_class=Policy(scale=s, category="none"),
                multi_late=replace(high, scale=selection["late"]),
                entropy=replace(high, scale=selection["late"], gate="entropy"),
                joint=replace(high, scale=selection["late"], gate="joint"),
                stress_late=high, stress_selected=gated, stress_matched=gated, stress_random=gated)
    return settings, bank


@torch.no_grad()
def run(cfg, device, levels=120):
    data = development(cfg)
    guide, best = auxiliary(cfg, data, device)
    readers, digests = protocol.readers(cfg, data, device)
    net, process, native = prior(cfg, device)
    selection, temp = fixed.locked(cfg, best, native)
    settings, bank = design(cfg, selection, levels)
    sampler = DDPM(net, process, guide, settings)
    test, groups, _, _ = protocol.test_cohort(cfg)
    root = folder(cfg)/f"levels_{levels}"
    first = folder(cfg)/"fixed_0"
    main = res.read_json(first/"protocol.json")
    if (json_hash(test.ids) != main["test_ids"] or digests != main["readers"]
            or selection != main["selection"] or temp != main["temperature"]):
        raise ValueError("The level study must use frozen primary resources")
    plan = settings["fixed"]
    batch = plan["batch"]
    fixed.archive(root/"protocol.json", dict(parent=file_hash(first/"protocol.json"),
                  design={k: asdict(p) for k, p in bank.items()}, sampling=settings["sampling"],
                  selection=selection, temperature=temp, code=file_hash(__file__)))
    clean, y = test.clean.to(device), test.labels.to(device)
    for name, source in groups.items():
        x = source.to(device)
        seed = settings["sampling"]["seed"]
        refs = [observations(guide, x, settings["observation"], settings["observation"]["seed"], batch, b)
                for b in (False, True)]
        recorded = res.read_json(first/name/"reference.json")["rows"]
        if (refs[0].prob.argmax(1).tolist() != recorded["single"]
                or refs[1].prob.argmax(1).tolist() != recorded["multi"]):
            raise ValueError("Different observations across levels")
        controls = protocol.gate_controls(refs[1], temp, selection["control"], plan["shuffle_seed"])
        dest = root/name
        baseline = None
        for key, p in bank.items():
            path = dest/(key+".json")
            if path.exists():
                if key == "ddpm":
                    baseline = torch.load(dest/"baseline.pt", map_location=device, weights_only=True)
                continue
            items = []
            for j, z in enumerate(x.split(batch)):
                sel = slice(j*batch, (j+1)*batch)
                control = key.removeprefix("stress_")
                gate = controls[control][sel] if control in controls else None
                o = fixed.slice_observation(refs[int(p.multi)], sel)
                items.append(sampler.run(z, p, seed+j, observation=o, temperature=temp, gate=gate))
            out = torch.cat(items)
            if key == "ddpm":
                baseline = out
                res.save_tensor(dest/"baseline.pt", baseline.cpu())
            rows = metrics.evaluate_images(out, clean, x, baseline, y, readers, guide)
            atomic_json(path, dict(rows=rows))
            hits = int((torch.tensor(rows["resnet18"]) == test.labels).sum())
            print(levels, name, key, hits, flush=True)
    summarize(cfg, levels)


def summarize(cfg, levels=120):
    root, main = folder(cfg)/f"levels_{levels}", folder(cfg)/"fixed_0"
    settings = res.read_json(root/"protocol.json")
    y = np.asarray(res.read_json(main/"protocol.json")["y"])
    rows, outcomes, contrasts = [], {}, []
    for source in SOURCES:
        refs = columns(res.read_json(main/source/"reference.json"))
        results = {name: columns(res.read_json(root/source/(name+".json"))) for name in settings["design"]}
        original = columns(res.read_json(main/source/"ddpm.json"))
        matched_sde = columns(res.read_json(main/source/f"diffpure_{levels}.json"))
        base = results["ddpm"]["resnet18"]
        for key, group in results.items():
            ref = refs["multi" if settings["design"][key]["multi"] else "single"]
            result = paired(y, group["resnet18"], base, ref)
            hits = {k: int((group[k] == y).sum()) for k in (*READERS, "auxiliary")}
            rows.append(dict(source=source, method=key, **hits, **result,
                             **{k: group[k].mean() for k in FIDELITY}))
        results.update(ddpm70=original, diffpure=matched_sde)
        outcomes[source] = {k: (v["resnet18"] == y).astype(float) for k, v in results.items()}
    pooled = {k: np.stack([outcomes[s][k] for s in SOURCES[1:]]).mean(0) for k in outcomes["clean"]}
    for name, values in pooled.items():
        for anchor in ("ddpm70", "ddpm", "diffpure", "multi_late", "stress_late", "stress_matched"):
            if name != anchor:
                contrasts.append(dict(method=name, anchor=anchor, accuracy=100*values.mean(),
                                      **difference(values-pooled[anchor])))
    write_csv(RECORDS/f"levels_{levels}.csv", rows)
    write_csv(RECORDS/f"levels_{levels}_diff.csv", contrasts)
