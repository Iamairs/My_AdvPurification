"""Validation-only comparison of removing a known Gaussian direction with and without preserving contrast."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.evaluation.arithmetic import evaluation_arithmetic
from .. import readout, resources
from . import evaluate, moments as mo, probes, protocol as p

CASES = ("preserve", "mean_only", "shifted")
STRENGTHS = (.125, .25, .5, 1.)


def reconstruct(image, field, strength, case="preserve", window=8, clamp=True):
    """Change the direction of centered texture using the actual field of this image.

    The only statistics retained are those of the DDIM output. Neither y nor x is given.
    For a flat block or a vanishing residual, fallback to the original output.
    """
    if image.shape != field.shape or case not in CASES or not 0 <= strength <= 1:
        raise ValueError("Unexpected contrast setting")
    if not strength:
        return image
    if case == "shifted":
        field = field.roll((field.size(-2)//2, field.size(-1)//2), (-2, -1))
    values = mo.tiles(image, window)
    z = mo.tiles(field, window)
    z = z-z.mean(1, keepdim=True)
    mean = values.mean(1, keepdim=True)
    centered = values-mean
    slope = (centered*z).sum(1, keepdim=True)/z.square().sum(1, keepdim=True).clamp_min(1.e-10)
    rotated = centered-strength*slope*z
    if case != "mean_only":
        energy = centered.square().sum(1, keepdim=True)
        left = rotated.square().sum(1, keepdim=True)
        gain = (energy.clamp_min(1.e-10)/left.clamp_min(1.e-10)).sqrt()
        rotated = torch.where((left > 1.e-10) & (energy > 1.e-10), rotated*gain, centered)
    result = F.pixel_shuffle(mean+rotated, window)
    return result.clamp(0, 1) if clamp else result


def choose(table):
    baseline, = [r for r in table if r["model"] == "direct" and r["case"] == "none"]
    passing = [r for r in table if (r["model"] == "direct" and r["case"] == "preserve"
               and r["hit"] >= 93 and r["clean"] >= 98 and r["ssim"]-baseline["ssim"] >= .02
               and r["rmse"] < baseline["rmse"] and r["edge_cos"] >= baseline["edge_cos"]
               and r["bright_iou"] >= baseline["bright_iou"])]
    return max(passing, key=lambda r: r["ssim"])["strength"] if passing else None


@torch.no_grad()
def run(cfg, data, device):
    chips = p.pilot(data, cfg)
    if len(chips) != 100 or not all(s.startswith("val/") for s in chips.ids):
        raise ValueError("Validation cohort required")
    opts = cfg["local_preconditioning"]
    level, seed = opts["level"], opts["validation_seed"]
    field = readout.fields(chips.clean, seed, 48, device)
    reader, _ = resources.frozen_reader(cfg, data, device)
    out = p.RESULTS/"contrast"
    records, table = [], []
    experiments = [("none", 0.)]+[(key, strength) for key in CASES for strength in STRENGTHS]
    sources = {}
    with evaluation_arithmetic("strict_fp32") as policy:
        for method in ("direct", "paired"):
            clean, c = evaluate.read(cfg, "pilot", method, level, seed, "clean")
            attacked, a = evaluate.read(cfg, "pilot", method, level, seed, "resnet18/pgd10")
            if clean != attacked or clean["ids"] != chips.ids or clean["fields"] != p.tensor_digest([field]):
                raise ValueError("Unpaired outputs")
            sources[method] = clean["weights"]
            for case, ratio in experiments:
                entries = []
                for i in range(0, len(chips), opts["eval_batch"]):
                    s = slice(i, i+opts["eval_batch"])
                    x, y, z, base_x, base_y = [v[s].to(device) for v in (
                        chips.clean, chips.observed, field, c["output"], a["output"])]
                    current = base_x, base_y
                    if case != "none":
                        current = tuple(reconstruct(v, z, ratio, case, clamp=False) for v in current)
                    rx, ry = [v.clamp(0, 1) for v in current]
                    info = probes.scores(reader, ry, rx, x, y, z)
                    before, after = [mo.stats(v)[1] for v in (base_y, ry)]
                    info.update(sd_change=(after-before).abs().flatten(1).mean(1)*255,
                                clipped=(current[1] != ry).float().flatten(1).mean(1))
                    fields = {k: v.cpu().tolist() for k, v in info.items()}
                    for j in range(len(x)):
                        entries.append(dict(model=method, case=case, strength=ratio, index=i+j,
                                            label=int(chips.labels[i+j]), **{k: v[j] for k, v in fields.items()}))
                hits = torch.tensor([r["pred"] == r["label"] for r in entries])
                refs = a["scores"]["resnet18"] == chips.labels
                if case == "none" and not torch.equal(hits, refs):
                    raise ValueError("Classifier changed")
                table.append(dict(model=method, case=case, strength=ratio, n=len(entries), hit=int(hits.sum()),
                                  clean=sum(r["clean_pred"] == r["label"] for r in entries),
                                  fixed=int((hits & ~refs).sum()), lost=int((~hits & refs).sum()),
                                  **{k: sum(row[k] for row in entries)/len(entries)
                                     for k in fields if k not in ("pred", "clean_pred")}))
                records.extend(entries)
                print(method, case, ratio, int(hits.sum()), table[-1]["clean"], round(table[-1]["ssim"], 4), flush=True)
    p.save_csv(out/"samples.csv", records)
    p.save_csv(out/"summary.csv", table)
    selection = dict(split="pilot", ids=json_hash(chips.ids), n=len(chips), code=file_hash(__file__),
                     level=level, seed=seed, methods=sources, field=p.tensor_digest([field]),
                     purpose="development_contrast_diagnostic", policy=policy, strength=choose(table))
    if (out/"selection.json").exists() and p.read_json(out/"selection.json") != selection:
        raise ValueError("Selection changed")
    atomic_json(out/"selection.json", selection)
    print("Selected strength", selection["strength"], flush=True)
