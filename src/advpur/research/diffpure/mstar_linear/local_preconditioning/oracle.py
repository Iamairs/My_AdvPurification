"""Validation-only interventions. Do not rank oracle rows alongside deployable methods."""
from __future__ import annotations

import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.evaluation.arithmetic import evaluation_arithmetic
from ...reference_mechanism.image_measures import measures
from ...semantic_reverse.paired_path import Schedule
from .. import readout, resources
from . import fit, model, moments as mo, protocol as p

CASES = ("original", "mean_only", "scale_only", "both", "unet_only", "skip_only", "early", "late")


def splice(original, oracle, case, k):
    """Replace means, scales, or one route while holding the attacked initial state fixed."""
    if case not in CASES:
        raise ValueError("Unknown validation intervention")
    if case == "original" or (case == "early" and k >= 10) or (case == "late" and k < 10):
        return original
    if case in ("both", "early", "late"):
        return oracle
    if case == "unet_only":
        return (oracle[0], *original[1:])
    if case == "skip_only":
        return (original[0], *oracle[1:])
    mean, scale = (oracle, original) if case == "mean_only" else (original, oracle)
    return (torch.cat((mean[0][:, :1], scale[0][:, 1:]), 1), mean[1], *scale[2:])


def run_path(net, board, y, z, original, oracle, case):
    state = board.start(y, z)
    for j, t in enumerate(board.grid):
        clock = torch.full((len(y),), t, dtype=torch.long, device=y.device)
        eps = net.epsilon(state, clock, board.ab[t], splice(original, oracle, case, j))
        state, _ = board.advance(state, eps, j)
    return ((state+1)*.5).clamp(0, 1)


@torch.no_grad()
def run(cfg, data, device):
    """A label-free replacement test with privileged access to x, exclusively on validation."""
    chips = p.pilot(data, cfg)
    if any(not sid.startswith("val/") for sid in chips.ids):
        raise ValueError("Never run a clean-reference intervention on the test set")
    opts = cfg["local_preconditioning"]
    seed, level, batch = opts["validation_seed"], opts["level"], opts["eval_batch"]
    z = readout.fields(chips.clean, seed, 48, device)
    reader, _ = resources.frozen_reader(cfg, data, device)
    net = fit.load(cfg, data, "paired", device)
    board = Schedule(net.process, level)
    from .evaluate import read
    stamp, pred = read(cfg, "pilot", "paired", level, seed, "resnet18/pgd10")
    _, normal = read(cfg, "pilot", "paired", level, seed, "clean")
    if (stamp["ids"] != chips.ids or stamp["fields"] != p.tensor_digest([z])
            or stamp["weights"] != p.tensor_digest(net.state_dict().values())):
        raise ValueError("Incorrect base observation")
    details = []
    with evaluation_arithmetic("strict_fp32"):
        for case in CASES:
            subset = []
            for i in range(0, len(chips), batch):
                s = slice(i, i+batch)
                x, y, field = [a[s].to(device) for a in (chips.clean, chips.observed, z)]
                actual, oracle = [model.context(img, net.record, "paired") for img in (y, x)]
                out = run_path(net, board, y, field, actual, oracle, case)
                if case == "original":
                    torch.testing.assert_close(out.cpu(), pred["output"][s], atol=0, rtol=0)
                scores = reader(out)
                restored = scores.argmax(1).cpu()
                residual = out-normal["output"][s].to(device)
                delta = y-x
                probe = (residual*delta).flatten(1).sum(1)/delta.square().flatten(1).sum(1).clamp_min(1e-12)
                stats = measures(out, x)
                stats.update(residual_mse=residual.square().flatten(1).mean(1)*255**2, projection=probe,
                             block_mean_mse=(mo.stats(out)[0]-mo.stats(x)[0]).square().flatten(1).mean(1)*255**2)
                for j in range(len(x)):
                    subset.append(dict(case=case, index=i+j, label=int(chips.labels[i+j]), prediction=int(restored[j]),
                                       correct=int(restored[j] == chips.labels[i+j]),
                                       **{k:float(v[j]) for k, v in stats.items()}))
            details.extend(subset)
            print(case, "validation", sum(r["correct"] for r in subset), "of", len(subset), flush=True)
    dest = p.RESULTS/"oracle"
    p.save_csv(dest/"samples.csv", details)
    base = [r for r in details if r["case"] == "original"]
    rows = []
    for case in CASES:
        part = [r for r in details if r["case"] == case]
        rows.append(dict(case=case, n=len(part), correct=sum(r["correct"] for r in part),
                         fixed=sum(r["correct"] > b["correct"] for r, b in zip(part, base, strict=True)),
                         lost=sum(r["correct"] < b["correct"] for r, b in zip(part, base, strict=True)),
                         **{k: sum(r[k] for r in part)/len(part) for k in stats}))
    p.save_csv(dest/"summary.csv", rows)
    atomic_json(dest/"protocol.json", dict(scope="oracle_validation_only", n=len(chips), ids=json_hash(chips.ids),
                seed=seed, level=level, ema=stamp["weights"], field=stamp["fields"], code=file_hash(__file__)))
