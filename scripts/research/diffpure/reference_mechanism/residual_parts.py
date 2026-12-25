"""Separate changes to the input correction and the freshly drawn Gaussian field."""
import math
import sys
import time

import numpy as np
import torch

from common import (DOC, OUT, begin, cat, fetch, gpu_memory, json_hash, load, paths, read,
                    read_csv, reg, ro, save, sha, tr, valid, write_rows)
from paired_readouts import draws, paired
import factor
from advpur.research.diffpure.reference_mechanism import spectral

ROOT = OUT/"residual_parts"
CASES = ("base", "correction", "subtract", "both", "independent", "reverse")
SEED = 817420
CONDITIONS = (100, 180)


def variants(x, base, n, independent, b):
    # h depends on the network prediction and the observed input, with no clean counterpart.
    h = base-x
    correction = base+b*h
    return dict(base=base, correction=correction, subtract=base-b*n, both=correction-b*n,
                independent=correction-b*independent, reverse=correction+b*n)


@torch.no_grad()
def extract(group, net, pur, condition, device, split, meta):
    ids, y, images, noise = group
    rng = torch.Generator().manual_seed(SEED+{"train": 0, "test": 1, "val": 2}[split])
    independent = torch.randn(noise.shape, generator=rng)
    alpha = {k: float(pur.process.alphas_cumprod[k-1]) for k in CONDITIONS}
    std = {k: .5*math.sqrt((1-v)/v) for k, v in alpha.items()}
    sd, b = std[100], std[180]/std[100]-1
    bs = meta["batch"]
    parts = {rt: [] for rt in images}
    for j in range(0, len(y), bs):
        sl = slice(j, j+bs)
        clean = images["clean"][sl].to(device)
        eps = noise[sl].to(device)
        n = sd*eps
        other = sd*independent[sl].to(device)
        for rt in images:
            x = images[rt][sl].to(device)
            z = factor.latent(pur, x, eps, 100, condition)
            base = factor.scaled(x, eps, 100, condition, 100, z, alpha)
            candidates = variants(x, base, n, other, b)
            expected = factor.scaled(x, eps, 100, condition, 180, z, alpha)
            torch.testing.assert_close(candidates["both"], expected, rtol=0, atol=2e-6)
            if rt == "clean":
                reference = candidates
            row = {}
            for name, latent in candidates.items():
                image = latent.clamp(0, 1)
                stats = tr.responses(net, image)[0]
                if not torch.isfinite(stats).all():
                    raise ValueError(f"Bad activation {split}, {condition}, {name}")
                diff = latent-reference[name]
                common = "base" if name in ("base", "subtract") else "correction"
                torch.testing.assert_close(diff, candidates[common]-reference[common], rtol=0, atol=1e-6)
                row[name] = dict(stats=stats.cpu(), before=spectral.size(diff).cpu(),
                                 after=spectral.size(image-reference[name].clamp(0, 1)).cpu(),
                                 clipped=((latent < 0) | (latent > 1)).float().mean((1, 2, 3)).cpu(),
                                 rmse=spectral.size(image-clean).cpu())
            parts[rt].append(row)
    result = {rt: {k: cat([part[k] for part in pieces]) for k in CASES} for rt, pieces in parts.items()}
    return dict(ids=ids, y=y, table=result)


@torch.no_grad()
def main(device):
    spec = begin(device, .1)
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    fc = paths.classifier(spec, "cpu").backbone.fc
    train = fetch(spec, "train", "clean")
    parent = read(DOC/"factor.json")
    if parent["source"] != json_hash(spec) or parent["script"] != sha(factor.__file__):
        raise ValueError("Invalid factorial baseline")
    meta = dict(parent=json_hash(parent), script=sha(__file__), conditions=list(CONDITIONS),
                cases=list(CASES), actual=100, outputs=list(CONDITIONS), seed=SEED, kernel=sha(ro.__file__),
                metrics=sha(spectral.__file__), batch=parent["batch"], device=device, torch=str(torch.__version__))
    paths.write_once(DOC/"residual_parts.json", meta)
    prior = {(r["split"], r["route"], r["sample"], r["variant"]): int(r["prediction"])
             for r in read_csv(DOC/"factor_items.csv")}
    start = time.monotonic()
    scores, comparisons, details, interaction = [], [], [], []
    for condition in CONDITIONS:
        for split in ("train", "val", "test"):
            path, key = ROOT/f"{condition}_{split}.pt", [json_hash(meta), condition, split]
            group = factor.cohort(spec, split, device)
            if not valid(path, key):
                save(path, extract(group, net, pur, condition, device, split, meta), key)
            pack = load(path, key)
            ids, label, table = pack["ids"], pack["y"], pack["table"]
            if ids != group[0] or not torch.equal(label, group[1]):
                raise ValueError("Incompatible cache")
            if split == "train":
                if train["ids"] != ids:
                    raise ValueError("Incorrect training row order")
                heads = {k: ro.SemanticReference(reg.select(v["stats"]), train["deep"][:, 0])
                         for k, v in table["clean"].items()}
                continue
            ix = draws(label, n=3000)
            clean = {k: heads[k](reg.select(v["stats"])) for k, v in table["clean"].items()}
            for rt, views in table.items():
                tag = dict(split=split, route=rt, condition=condition)
                pred, hits = {}, {}
                for name, fields in views.items():
                    target = heads[name](reg.select(fields["stats"]))
                    p = fc(target).argmax(1)
                    pred[name] = p.tolist()
                    hits[name] = (p == label).numpy()
                    changed = None
                    if name in ("base", "both"):
                        model = f"{condition}_{100 if name == 'base' else 180}"
                        changed = sum(a != prior[split, rt, sid, model] for sid, a in zip(ids, pred[name]))
                        if changed > 1:
                            raise ValueError(f"Unexpected replay mismatch {tag}, {name}: {changed}")
                    scores.append(dict(**tag, method=name, n=len(label), correct=int(hits[name].sum()),
                                       pct=round(100*float(hits[name].mean()), 5), replay_changes=changed,
                                       drift=float((target-clean[name]).square().mean()),
                                       **{k: float(v.mean()) for k, v in fields.items() if k != "stats"}))
                for i, sid in enumerate(ids):
                    details.append(dict(**tag, sample=sid, label=int(label[i]), **{k: pred[k][i] for k in CASES}))
                for name, ref in (("both", "base"), ("both", "correction"), ("both", "subtract"),
                                  ("both", "independent"), ("both", "reverse"), ("subtract", "base"),
                                  ("correction", "base")):
                    comparisons.append(dict(**tag, method=name, baseline=ref, **paired(hits[name], hits[ref], ix)))
                shift = 100*(hits["both"].astype(float)-hits["subtract"]-hits["correction"]+hits["base"])
                lo, hi = np.quantile(shift[ix].mean(1), [.025, .975])
                interaction.append(dict(**tag, n=len(label), interaction_pp=round(float(shift.mean()), 5),
                                        lo=round(float(lo), 5), hi=round(float(hi), 5)))
                print(split, rt, condition, [r["correct"] for r in scores[-6:]], round(time.monotonic()-start, 1),
                      gpu_memory(device), flush=True)
    for suffix, result in (("", scores), ("_paired", comparisons), ("_items", details), ("_interaction", interaction)):
        write_rows(DOC/f"residual_parts{suffix}.csv", result)


if __name__ == "__main__":
    main(sys.argv[1])
