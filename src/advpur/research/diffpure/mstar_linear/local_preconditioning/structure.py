"""Separate calibration of block moments from actual spatial alignment with the same chip."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.evaluation.arithmetic import evaluation_arithmetic
from ...reference_mechanism.image_measures import structural_similarity
from .. import readout, resources
from . import diagnose, evaluate, fit, moments as mo, protocol as p


def parts(x, pred, w=8):
    """Exact population MSE decomposition, including flat patches, all in gray levels²."""
    u, v = mo.tiles(x*255, w), mo.tiles(pred*255, w)
    m, a = u.mean(1), v.mean(1)
    U, V = u-m[:, None], v-a[:, None]
    sx, sy = U.square().mean(1).sqrt(), V.square().mean(1).sqrt()
    cov = (U*V).mean(1)
    return dict(mean_error=(m-a).square(), scale_error=(sx-sy).square(),
                alignment_error=2*(sx*sy-cov), original_sd=sx, output_sd=sy,
                mse=(u-v).square().mean(1))


def seam(img, w=8):
    """Absolute first differences across the block grid, divided by those inside blocks."""
    inner, outer = [], []
    for axis in (-1, -2):
        d = img.movedim(axis, -1).diff(dim=-1).abs()
        mask = torch.arange(1, d.size(-1)+1, device=img.device) % w == 0
        inner.append(d[..., ~mask].flatten(1).mean(1))
        outer.append(d[..., mask].flatten(1).mean(1))
    return torch.stack(outer).mean(0)/torch.stack(inner).mean(0).clamp_min(1e-8)


def cache_parts(cfg, split, runs, seed, subdir):
    """Use already scored images. Window diagnostics never use labels as network inputs."""
    rows = []
    stamp, raw = evaluate.read(cfg, split, "raw", 120, seed, "clean")
    x = raw["output"]
    base_seam = float(seam(x).mean())
    for variant, level in runs:
        for group in stamp["groups"]:
            info, record = evaluate.read(cfg, split, variant, level, seed, group)
            if info["ids"] != stamp["ids"] or info["fields"] != stamp["fields"]:
                raise ValueError("Pairing changed")
            result = record["output"]
            values = parts(x, result)
            torch.testing.assert_close(sum(values[k] for k in ("mean_error", "scale_error", "alignment_error")),
                                       values["mse"], rtol=2e-5, atol=.012)
            torch.testing.assert_close(values["mse"].flatten(1).mean(1), record["scores"]["mse"],
                                       rtol=2e-5, atol=.0005)
            rows.append(dict(run=f"{variant}_{level}", group=group, n=len(x), seam_clean=base_seam,
                             seam=float(seam(result).mean()), **{k: float(v.double().mean()) for k, v in values.items()}))
    p.save_csv(p.RESULTS/subdir/"structure.csv", rows)


@torch.no_grad()
def run(cfg, data, device, variants):
    """A paired 100-chip validation diagnostic. Estimate the contribution of every DDIM step."""
    chips = p.pilot(data, cfg)
    reader, _ = resources.frozen_reader(cfg, data, device)
    opts = cfg["local_preconditioning"]
    z = readout.fields(chips.clean, opts["validation_seed"], 48, device)
    batch = opts["eval_batch"]
    level = opts["level"]
    directory = p.RESULTS/"steps"
    with evaluation_arithmetic("strict_fp32") as arithmetic:
        for variant in variants:
            net = fit.load(cfg, data, variant, device)
            scores = defaultdict(lambda: defaultdict(list))
            for i in range(0, len(chips), batch):
                s = slice(i, i+batch)
                x, y, field, labels = [v[s].to(device) for v in (chips.clean, chips.observed, z, chips.labels)]

                def observe(j, t, state, estimate):
                    c, a = estimate.chunk(2)
                    info = diagnose.decomposition(estimate, x)
                    info.update({"ssim": structural_similarity(a, x), "seam": seam(a),
                                 "accuracy": (reader(a).argmax(1) == labels).float(),
                                 "clean_accuracy": (reader(c).argmax(1) == labels).float()})
                    info.update({k: v.flatten(1).mean(1) for k, v in parts(x, a).items()})
                    for k, v in info.items():
                        scores[j, t][k].append(v)

                net(torch.cat((x, y)), torch.cat((field, field)), level, record_step=observe)
            rows = []
            for (j, t), items in scores.items():
                row = {k: float(torch.cat(v).double().mean()) for k, v in items.items()}
                if (abs(row["total"]-row["mse"]) > .001
                        or abs(row["mean_error"]+row["scale_error"]+row["alignment_error"]-row["mse"]) > .001):
                    raise ValueError("Inconsistent decomposition")
                rows.append(dict(method=variant, n=len(chips), step=j+1, level=t+1, **row))
            p.save_csv(directory/f"{variant}.csv", rows)
            print("trajectory", variant, rows[0], rows[-1], flush=True)
            del net
        atomic_json(directory/"protocol.json", dict(chips=json_hash(chips.ids), n=len(chips),
                    fields=p.tensor_digest([z]), code=file_hash(Path(__file__)), policy=arithmetic,
                    level=level, methods=variants, purpose="development"))
