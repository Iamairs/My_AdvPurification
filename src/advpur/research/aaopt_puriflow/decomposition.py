"""Matched-input diagnostics at fixed noise. No additional inference, fitting or selection."""
from __future__ import annotations

import argparse

import numpy as np
import torch

from ..mimicdiffusion.statistics import bootstrap, interval, paired
from . import protocol as p, report

INITIALS = {
    "puriflow_iosd_fixed": ("iosd_fixed", "mdsr"),
    "puriflow": ("diffpure", "mdsr"), "cubic_sde": ("diffpure", "cubic"),
    "puriflow_iosd": ("iosd", "mdsr"), "puriflow_aa": ("diffpure", "mdsr_aa"),
    "real_sde": ("diffpure", "real"), "puriflow10": ("diffpure10", "mdsr"),
    "real10": ("diffpure10", "real"), "cubic10": ("diffpure10", "cubic"),
}


def power(x):
    return x.square().flatten(1).mean(1)


def parts(clean, processed_clean, processed_attack):
    """Expand ||P(y)−x||² for the same random field in P(x) and P(y), in 8-bit units."""
    fixed = (processed_clean.double()-clean.double())*255
    response = (processed_attack.double()-processed_clean.double())*255
    full = power((processed_attack.double()-clean.double())*255)
    drift, effect = power(fixed), power(response)
    cross = 2*(fixed*response).flatten(1).mean(1)
    torch.testing.assert_close(drift+effect+cross, full, rtol=1e-10, atol=1e-9)
    return dict(total_mse=full.numpy(), clean_mse=drift.numpy(), response_mse=effect.numpy(),
                cross=cross.numpy(), response_rmse=effect.sqrt().numpy())


def differences(actual, ref, draws):
    a, b = actual["hit"], ref["hit"]
    delta = paired(draws, a[1:], b[1:])
    rms = (actual["images"]-ref["images"]).square().mean((2, 3, 4)).sqrt()*255
    delta["clean_rms"] = float(rms[0].mean())
    delta["attack_rms"] = float(rms[1:].mean())
    delta["disagreement"] = float(np.mean(actual["pred"][1:] != ref["pred"][1:])*100)
    for k in ("response_rmse", "clean_mse", "response_mse", "cross", "total_mse"):
        stats = interval(draws, actual[k]-ref[k])
        delta.update({k+"_"+s: value for s, value in stats.items()})
    return delta


def run(ds, partial=False):
    doc = p.DOC / ds
    cohort = p.r.sar.read_json(doc / "cohort.json")
    if partial:
        doc = p.root(ds) / "preview"
    names = list(p.r.sar.read_json(doc / "methods.json")["weights"])
    draws = bootstrap(cohort["labels"], **p.settings()["bootstrap"])
    values, detail = {}, []
    for name in names:
        items = [report.payload(ds, cohort, name, key)[0] for key in p.ROUTES]
        images = torch.stack([x["image"] for x in items])
        pred = np.stack([x["pred"].numpy() for x in items])
        hit = pred == np.asarray(cohort["labels"])
        if name == "input":
            clean = images[0]
        results = [parts(clean, images[0], row) for row in images[1:]]
        metrics = {k: np.stack([r[k] for r in results]) for k in results[0]}
        eligible = np.broadcast_to(hit[0], hit[1:].shape)
        detail.append(dict(method=name, clean_correct=int(hit[0].sum()), both=int((eligible & hit[1:]).sum()),
                           new_errors=int((eligible & ~hit[1:]).sum()),
                           new_success=int((~eligible & hit[1:]).sum()),
                           identical_pred=int((pred[0] == pred[1:]).sum()),
                           **{k: np.mean(v) for k, v in metrics.items()}))
        values[name] = dict(pred=pred, hit=hit, images=images, **metrics)
    report.store(doc / "decomposition.csv", detail)
    effects = []
    for a, b in report.CONTRASTS:
        if a not in values or b not in values:
            continue
        record = differences(values[a], values[b], draws)
        if a in INITIALS and b == INITIALS[a][0]:
            init = values[INITIALS[a][1]]["images"]
            initial = (init-values["input"]["images"]).square().mean((2, 3, 4)).sqrt()*255
            scale = record["attack_rms"]/float(initial[1:].mean())
        else:
            scale = None
        effects.append(dict(method=a, reference=b, output_vs_initial_rms=scale, **record))
    if effects:
        report.store(doc / "effects.csv", effects)
    print(ds, len(detail), "decomposed,", len(effects), "matched effects", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=p.r.DATASETS)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    run(args.dataset, args.partial)
