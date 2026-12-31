"""Post-hoc diagnostic of ordinary-guide collapse. No changes to the locked main policies."""
from __future__ import annotations

from dataclasses import replace

import torch

from ...common.artifacts import atomic_json
from . import fixed, metrics, protocol
from .guidance import Policy
from .reference import observe
from .report import READERS, write_csv
from .resources import RECORDS, auxiliary, development, folder, res
from .sampling import DDPM, prior


def variants(scale):
    high = Policy(scale=scale)
    return {
        "ddpm": Policy(scale=0),
        "both_5": Policy(scale=5),
        "both_20": Policy(scale=20),
        "both_80": Policy(scale=80),
        "both": high,
        "class_only": replace(high, feature=False),
        "feature_only": replace(high, category="none"),
        "soft_input": replace(high, category="reference"),
        "multi": replace(high, multi=True),
        "entropy": replace(high, multi=True, gate="entropy"),
        "joint": replace(high, multi=True, gate="joint"),
    }


@torch.no_grad()
def run(cfg, device):
    settings = cfg["agdm"]
    data = development(cfg)
    aux, best = auxiliary(cfg, data, device)
    readers, _ = protocol.readers(cfg, data, device)
    guide = readers["resnet18"]
    net, process, native = prior(cfg, device)
    selection, temp = fixed.locked(cfg, best, native)
    bank = variants(selection["constant"])
    sampler = DDPM(net, process, guide, settings)
    test, inputs, _, _ = protocol.test_cohort(cfg)
    clean, y = test.clean.to(device), test.labels.to(device)
    root = folder(cfg)
    batch = settings["fixed"]["batch"]
    results, trajectory, predictions = [], [], []
    for key in ("clean", "pgd"):
        dest = root/"ordinary"/key
        reference = res.read_json(root/"fixed_0"/key/"input.json")["rows"]["resnet18"]
        base = torch.load(root/"fixed_0"/key/"baseline.pt", map_location=device, weights_only=True)
        x = inputs[key].to(device)
        for name, p in bank.items():
            file = dest/(name+".json")
            if file.is_file():
                record = res.read_json(file)
            else:
                images, path = [], []
                for j, z in enumerate(x.split(batch)):
                    observed = observe(guide, z, settings["observation"], settings["observation"]["seed"]+j,
                                       multi=p.multi)
                    def remember(level, state, *_):
                        if level in (70, 60, 50, 40, 35, 30, 25, 20, 15, 10, 5, 3, 2, 1, 0):
                            prob = guide(((state+1)*.5).clamp(0, 1)).softmax(1)
                            path.append((level, prob.max(1)))
                    out = sampler.run(z, p, settings["sampling"]["seed"]+j, observation=observed,
                                      temperature=temp, trace=remember)
                    images.append(out)
                images = torch.cat(images)
                rows = metrics.evaluate_images(images, clean, x, base, y, readers, aux)
                check = {"ddpm": "ddpm", "both": "adapted_ordinary"}.get(name)
                if check:
                    saved = res.read_json(root/"fixed_0"/key/(check+".json"))
                    if rows["resnet18"] != saved["rows"]["resnet18"]:
                        raise ValueError("Different model or different noise path in ordinary-guide ablation")
                curves = []
                for t in sorted({idx for idx, _ in path}, reverse=True):
                    probs = torch.cat([v.values for idx, v in path if t == idx])
                    pred = torch.cat([v.indices for idx, v in path if t == idx])
                    hist = torch.bincount(pred, minlength=10)
                    curves.append(dict(source=key, method=name, t=t, n=len(y), hits=int((pred == y).sum()),
                                       confidence=float(probs.mean()), high_conf_wrong=int(((pred != y) & (probs > .9)).sum()),
                                       mode=int(hist.argmax()), mode_count=int(hist.max()), zil131=int(hist[8]),
                                       follows_final=int((pred == torch.tensor(rows["resnet18"], device=device)).sum())))
                record = dict(rows=rows, trajectory=curves)
                atomic_json(file, record)
            rows = record["rows"]
            trajectory.extend(record["trajectory"])
            targets = y.tolist()
            predictions.extend(dict(source=key, method=name, index=i, y=label, input=reference[i],
                                    output=rows["resnet18"][i]) for i, label in enumerate(targets))
            hits = {k: sum(a == b for a, b in zip(targets, rows[k])) for k in READERS}
            results.append(dict(source=key, method=name, n=len(targets), **hits,
                                input_agreement=sum(a == b for a, b in zip(reference, rows["resnet18"])),
                                **{k: sum(rows[k])/len(targets)
                                   for k in ("rmse255", "ssim", "edge_cos", "delta_base255")}))
            print(key, name, hits, flush=True)
    write_csv(RECORDS/"ordinary.csv", results)
    write_csv(RECORDS/"ordinary_trajectory.csv", trajectory)
    write_csv(RECORDS/"ordinary_predictions.csv", predictions)
