"""Frozen-weight, label-free probes. Evaluate exclusively on the predefined validation subset."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.evaluation.arithmetic import evaluation_arithmetic
from ...reference_mechanism.image_measures import measures
from ...semantic_reverse.paired_path import Schedule
from .. import readout, resources
from . import evaluate, fit, model, moments as mo, protocol as p, structure

# No re-training: changing k or r in a fixed network may induce a scale mismatch.
SWAPS = ("original", "gaussian_k", "gaussian_r", "gaussian_both", "late_state", "late_previous",
         "late_gaussian_k", "late_gaussian_r")
PROJECTIONS = ("none", "half", "full", "local", "misaligned")


def substitute(ctx, state, estimate, ab, window, previous, index, case):
    if case not in SWAPS:
        raise ValueError(case)
    if case == "original" or (index < 10 and case.startswith("late_")):
        return model.equivalent_epsilon(state, estimate, ab, ctx, window)
    a, b = ab
    sigma = b/(2*a)
    _, mean, variance, slope, remainder = ctx
    u = (state/a+1)*.5
    if case in ("late_state", "late_previous"):
        # Only the centering term in the output formula is changed. The U-Net sees the
        # original, possibly corrupted statistics. The previous estimate is in [0,1].
        centre = u if case == "late_state" else previous
        if centre is None:
            raise ValueError("Expected a previous estimate")
        mean = mo.stats(centre, window)[0]
    k, r = mo.coefficients(variance, slope, remainder, sigma)
    kg, rg = mo.coefficients(variance, 1., 0., sigma)
    if case.endswith("_k") or case == "gaussian_both":
        k = kg
    if case.endswith("_r") or case == "gaussian_both":
        r = rg
    mean, k, r = mo.full(torch.cat((mean, k, r), 1), window).chunk(3, 1)
    return ((1-k)*(u-mean)+r*estimate)/sigma


def replay(net, y, z, level, case):
    if net.method != "paired":
        raise ValueError("This intervention assumes paired local moments")
    ctx = model.context(y, net.record, "paired")
    board = Schedule(net.process, level)
    state, previous = board.start(y, z), None
    for j, t in enumerate(board.grid):
        clock = torch.full((len(y),), t, dtype=torch.long, device=y.device)
        estimate = net.unet(torch.cat((state, ctx[0]), 1), clock)[:, :1].float()
        eps = substitute(ctx, state, estimate, board.ab[t], net.record["window"], previous, j, case)
        state, clean = board.advance(state, eps, j)
        previous = (clean+1)*.5
    return ((state+1)*.5).clamp(0, 1)


def project(image, field, case, window=8):
    """Remove the fitted component along the known, within-window centered Gaussian field.

    'local' fits one slope per window. 'full' and 'half' fit one shared slope per
    image. Neither y nor x is used. The reference moves the field by half an image.
    """
    if case not in PROJECTIONS:
        raise ValueError(case)
    if case == "none":
        return image
    if case == "misaligned":
        field = field.roll((field.size(-2)//2, field.size(-1)//2), (-2, -1))
    z, out = mo.tiles(field, window), mo.tiles(image, window)
    z = z-z.mean(1, keepdim=True)
    delta = out-out.mean(1, keepdim=True)
    axes = (1,) if case == "local" else (1, 2, 3)
    slope = (delta*z).sum(axes, keepdim=True)/z.square().sum(axes, keepdim=True).clamp_min(1e-10)
    restored = out-(.5 if case == "half" else 1.)*slope*z
    return F.pixel_shuffle(restored, window).clamp(0, 1)


def scores(reader, result, clean_path, x, y, z):
    dx = clean_path-x
    dy = result-clean_path
    attack = y-x
    stats = measures(result, x)
    stats.update(clean_ssim=measures(clean_path, x)["ssim"],
                 clean_pred=reader(clean_path).argmax(1), pred=reader(result).argmax(1),
                 seam=structure.seam(result), remaining=(dy*255).square().flatten(1).mean(1),
                 clean_mse=(dx*255).square().flatten(1).mean(1),
                 injected_gray=((result-x)*z*255).flatten(1).mean(1),
                 projection=(dy*attack).flatten(1).sum(1)/attack.square().flatten(1).sum(1).clamp_min(1e-12))
    return stats


@torch.no_grad()
def run(cfg, data, device):
    chips = p.pilot(data, cfg)
    if len(chips) != 100 or not all(k.startswith("val/") for k in chips.ids):
        raise ValueError("Only development validation chips are allowed")
    opts = cfg["local_preconditioning"]
    seed, level, batch = opts["validation_seed"], opts["level"], opts["eval_batch"]
    field = readout.fields(chips.clean, seed, 48, device)
    reader, _ = resources.frozen_reader(cfg, data, device)
    output = p.RESULTS/"probes"
    rows, records, refs = [], [], {}
    with evaluation_arithmetic("strict_fp32") as policy:
        for method in ("paired", "direct", "gaussian", "global", "condition"):
            data_c, c = evaluate.read(cfg, "pilot", method, level, seed, "clean")
            data_y, a = evaluate.read(cfg, "pilot", method, level, seed, "resnet18/pgd10")
            if data_y != data_c or data_c["ids"] != chips.ids or data_c["fields"] != p.tensor_digest([field]):
                raise ValueError("Unexpected inputs or random field")
            refs[method] = data_c["weights"]
            if method == "paired":
                net = fit.load(cfg, data, "paired", device)
                if p.tensor_digest(net.state_dict().values()) != refs[method]:
                    raise ValueError("Unexpected weights")
            baselines = a["scores"]["resnet18"] == chips.labels
            cases = list(SWAPS) if method == "paired" else []
            for case in cases+list(PROJECTIONS):
                entries = []
                for i in range(0, len(chips), batch):
                    idx = slice(i, i+batch)
                    x, y, z, pc, pa = [v[idx].to(device) for v in (
                        chips.clean, chips.observed, field, c["output"], a["output"])]
                    if case in SWAPS:
                        rx, ry = [replay(net, image, z, level, case) for image in (x, y)]
                        if case == "original":
                            torch.testing.assert_close(rx, pc, atol=0, rtol=0)
                            torch.testing.assert_close(ry, pa, atol=0, rtol=0)
                    else:
                        rx, ry = [project(v, z, case) for v in (pc, pa)]
                    info = {k: v.cpu().tolist() for k, v in scores(reader, ry, rx, x, y, z).items()}
                    for j in range(len(x)):
                        entries.append(dict(model=method, case=case, index=i+j, label=int(chips.labels[i+j]),
                                            **{k: v[j] for k, v in info.items()}))
                valid = torch.tensor([v["pred"] == v["label"] for v in entries])
                if case in ("none", "original") and not torch.equal(valid, baselines):
                    raise ValueError("Different classifier output")
                records.extend(entries)
                rows.append(dict(model=method, case=case, n=len(entries), hit=int(valid.sum()),
                                 clean=sum(v["clean_pred"] == v["label"] for v in entries),
                                 fixed=int((~baselines & valid).sum()), lost=int((baselines & ~valid).sum()),
                                 **{k: sum(r[k] for r in entries)/len(entries)
                                    for k in info if k not in ("clean_pred", "pred")}))
                print(method, case, rows[-1]["hit"], "SSIM", round(rows[-1]["ssim"], 4), flush=True)
    p.save_csv(output/"samples.csv", records)
    p.save_csv(output/"summary.csv", rows)
    atomic_json(output/"protocol.json", dict(split="pilot", n=len(chips), ids=json_hash(chips.ids),
                level=level, seed=seed, field=p.tensor_digest([field]), code=file_hash(__file__),
                weights=refs, arithmetic=policy, purpose="post_hoc_validation_frozen_networks"))
