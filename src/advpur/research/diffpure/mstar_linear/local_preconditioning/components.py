"""Validation-only diagnostic on already purified outputs. All eight combinations are evaluated."""
from __future__ import annotations

from math import factorial

import numpy as np
import torch
from torch.nn import functional as F

from .....common.artifacts import atomic_json, file_hash, json_hash
from .. import resources
from . import evaluate, model, moments as mo, protocol as p

NAMES = ("mean", "contrast", "remainder")


def split_response(clean_out, adv_out, window=8, shift=0):
    """Split their difference into orthogonal patch-constant, parallel and residual vectors."""
    blocks = mo.tiles(clean_out, window, shift)
    diff = mo.tiles(adv_out-clean_out, window, shift)
    m = diff.mean(1, keepdim=True)
    signal = blocks-blocks.mean(1, keepdim=True)
    norm = signal.square().sum(1, keepdim=True)
    projection = (signal*(diff-m)).sum(1, keepdim=True)/norm.clamp_min(1.e-12)
    same = torch.where(norm > 1.e-12, projection, 0.)*signal
    means = m.expand_as(diff)
    def restore(z):
        return F.pixel_shuffle(z, window).roll((shift, shift), (-2, -1))
    return tuple(restore(v) for v in (means, same, diff-m-same))


def shapley(values):
    """Symmetric contributions to the difference from the all-clean to the full observed path."""
    y = np.asarray(values, dtype=float)
    if len(y) != 8 or not np.isfinite(y).all():
        raise ValueError("Need finite values from all 8 subsets")
    terms = []
    for i in range(3):
        total = np.zeros_like(y[0])
        for mask in range(8):
            if not mask & (1 << i):
                k = mask.bit_count()
                total += factorial(k)*factorial(2-k)/6*(y[mask | (1 << i)]-y[mask])
        terms.append(total)
    np.testing.assert_allclose(sum(terms), y[7]-y[0], atol=1.e-10)
    return terms


@torch.no_grad()
def audit(cfg):
    """On CPU with a frozen reader. Privileged clean path is unavailable to purification."""
    data = p.development(cfg)
    chips = p.pilot(data, cfg)
    if not all(s.startswith("val/") for s in chips.ids):
        raise ValueError("Use only the validation cohort")
    reader, meta = resources.frozen_reader(cfg, data, torch.device("cpu"))
    opts = cfg["local_preconditioning"]
    seed, level = opts["validation_seed"], opts["level"]
    out = p.RESULTS/"components"
    rows, details, specs = [], [], {}
    for method in model.METHODS:
        mc, c = evaluate.read(cfg, "pilot", method, level, seed, "clean")
        ma, a = evaluate.read(cfg, "pilot", method, level, seed, "resnet18/pgd10")
        if mc != ma or mc["ids"] != chips.ids or meta["sha256"] != mc["readers"]["resnet18"]:
            raise ValueError("Wrong validation pair")
        specs[method] = dict(weights=mc["weights"], field=mc["fields"])
        for shift in (0, 4):
            orig, actual = c["output"].double(), a["output"].double()
            parts = split_response(orig, actual, 8, shift)
            torch.testing.assert_close(orig+sum(parts), actual, atol=1.e-10, rtol=1.e-10)
            energy = torch.stack([(part*255).square().flatten(1).mean(1) for part in parts])
            torch.testing.assert_close(energy.sum(0), ((actual-orig)*255).square().flatten(1).mean(1))
            hits, margins = [], []
            for mask in range(8):
                merged = orig+sum(t for i, t in enumerate(parts) if mask & (1 << i))
                fraction = ((merged < 0) | (merged > 1)).double().flatten(1).mean(1)
                image = merged.clamp(0, 1).float()
                logits = torch.cat([reader(batch) for batch in image.split(opts["eval_batch"])])
                if not logits.isfinite().all():
                    raise ValueError("Invalid classifier outputs")
                labels = chips.labels
                predicted = logits.argmax(1)
                if mask in (0, 7):
                    raw = c if mask == 0 else a
                    if not torch.equal(predicted, raw["scores"]["resnet18"]):
                        raise ValueError("CPU and registered GPU endpoint predictions differ")
                hits.append((labels == predicted).double().numpy())
                other = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf)
                margin = logits.gather(1, labels[:, None]).ravel()-other.max(1).values
                margins.append(margin.double().numpy())
                for j in range(len(labels)):
                    details.append(dict(model=method, shift=shift, mask=mask, index=j, label=int(labels[j]),
                                        pred=int(predicted[j]), margin=float(margin[j]), clip=float(fraction[j])))
            # Positive values mean that this component accounts for a drop in accuracy or margin.
            loss = shapley(-np.stack(hits))
            logits_loss = shapley(-np.stack(margins))
            row = dict(model=method, shift=shift, n=len(chips),
                       **{f"correct_{i}": int(v.sum()) for i, v in enumerate(hits)})
            for i, key in enumerate(NAMES):
                row[key+"_mse"] = float(energy[i].mean())
                row[key+"_accuracy_drop"] = float(loss[i].mean())
                row[key+"_margin_drop"] = float(logits_loss[i].mean())
            print(method, shift, "hits", [int(a.sum()) for a in hits],
                  "drop", [round(float(v.mean()), 4) for v in loss], flush=True)
            rows.append(row)
    p.save_csv(out/"summary.csv", rows)
    p.save_csv(out/"readouts.csv", details)
    atomic_json(out/"protocol.json", dict(n=len(chips), split="pilot", ids=json_hash(chips.ids),
                scope="privileged_clean_output_validation_diagnostic", window=8, shifts=[0, 4],
                seed=seed, level=level, reader=meta["sha256"], code=file_hash(__file__),
                inputs=specs, bit_order=NAMES, device="cpu_fp32_readout_float64_decomposition"))
