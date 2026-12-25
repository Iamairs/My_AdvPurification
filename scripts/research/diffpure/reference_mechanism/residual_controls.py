"""Separate residual direction, reintroduced noise and ordinary smoothing with matched inputs."""
import math
import sys
import time

import torch

from common import (DOC, OUT, begin, cat, fetch, gpu_memory, json_hash, load, paths, read,
                    read_csv, reg, ro, save, sha, tr, valid, write_rows)
from paired_readouts import draws, paired
from sweep import BS, cohort, filters
from advpur.research.diffpure.reference_mechanism import spectral
import factor

SEED = 817420
WIDTHS = (1, 2, 4, 8)
ROOT = OUT/"residual_controls"


def matched(x, residual):
    scale = lambda v: v.square().mean((1, 2, 3), keepdim=True).sqrt()
    return x*(scale(residual)/scale(x).clamp_min(1e-8))


def choices(y, base, eps, independent, ratio):
    # All operations are before display clipping. lambda = sigma_180 / sigma_100.
    delta = (ratio-1)*(y-base)
    reference = dict(noisy=y, base=base, extrapolated=base-delta, opposite=base+delta,
                     actual_noise=base-matched(eps, delta), fresh_noise=base-matched(independent, delta),
                     shifted=base-delta.roll((64, 64), (-1, -2)))
    for width in WIDTHS:
        smooth = filters.gaussian(y, width)
        reference["smooth_"+str(width)] = smooth
        reference["extend_"+str(width)] = smooth-(ratio-1)*(y-smooth)
    return reference


def extract(z, net, clean):
    fields = {}
    for name, a in z.items():
        img = a.clamp(0, 1)
        stats = tr.responses(net, img)[0]
        if not torch.isfinite(stats).all():
            raise ValueError(f"Bad response for {name}")
        fields[name] = dict(stats=stats.cpu(), rmse=spectral.size(img-clean).cpu(),
                            clipped=((a < 0) | (a > 1)).float().mean((1, 2, 3)).cpu(),
                            step=spectral.size(a-z["base"]).cpu())
    return fields


@torch.no_grad()
def main(device):
    spec = begin(device)
    train = fetch(spec, "train", "clean")
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    fc = paths.classifier(spec, "cpu").backbone.fc
    alpha = {k: float(pur.process.alphas_cumprod[k-1]) for k in (100, 180)}
    sd = {k: .5*math.sqrt((1-v)/v) for k, v in alpha.items()}
    ratio = sd[180]/sd[100]
    prior = read(DOC/"factor.json")
    assert prior["source"] == json_hash(spec) and prior["script"] == sha(factor.__file__)
    meta = dict(parent=json_hash(prior), actual=100, condition=100, ratio=ratio, seed=SEED, widths=list(WIDTHS),
                script=sha(__file__), filters=sha(filters.__file__), batch=BS, torch=str(torch.__version__),
                reference=sha(ro.__file__), device=device)
    paths.write_once(DOC/"residual_controls.json", meta)
    previous = {(r["route"], r["variant"], r["sample"]): int(r["prediction"])
                for r in read_csv(DOC/"factor_items.csv") if r["split"] == "test"}
    start, summary, comparisons, details = time.monotonic(), [], [], []
    for split in ("train", "test"):
        ids, y, images, noise = cohort(spec, split, device)
        if split == "train":
            assert ids == train["ids"]
        else:
            ix = draws(y, n=3000)
        rng = torch.Generator().manual_seed(SEED+int(split == "test"))
        new_noise = torch.randn(noise.shape, generator=rng)
        for route, batch in images.items():
            path, identity = ROOT/f"{split}_{route}.pt", [json_hash(meta), split, route, json_hash(ids)]
            if not valid(path, identity):
                chunks = []
                for j in range(0, len(y), BS):
                    sl = slice(j, j+BS)
                    x = batch[sl].to(device)
                    eps = noise[sl].to(device)
                    base = factor.latent(pur, x, eps, 100, 100)
                    z = choices(x+eps*sd[100], base, eps, new_noise[sl].to(device), ratio)
                    if j == 0:
                        expected = factor.scaled(x, eps, 100, 100, 180, base, alpha)
                        torch.testing.assert_close(z["extrapolated"], expected, atol=1e-6, rtol=0)
                    chunks.append(extract(z, net, images["clean"][sl].to(device)))
                save(path, {k: cat([part[k] for part in chunks]) for k in chunks[0]}, identity)
            data = load(path, identity)
            for name in ("opposite", "actual_noise", "fresh_noise", "shifted"):
                torch.testing.assert_close(data[name]["step"], data["extrapolated"]["step"], atol=.0001, rtol=1e-5)
            if split == "train":
                fits = {k: ro.SemanticReference(reg.select(v["stats"]), train["deep"][:, 0]) for k, v in data.items()}
                continue
            if route == "clean":
                clean = {k: fits[k](reg.select(v["stats"])) for k, v in data.items()}
            preds = {}
            for name, value in data.items():
                vectors = fits[name](reg.select(value["stats"]))
                p = fc(vectors).argmax(1)
                preds[name] = p
                hits = int((p == y).sum())
                check = {"base": "100_100", "extrapolated": "100_180"}.get(name)
                changed = sum(a != previous[route, check, sid] for a, sid in zip(p.tolist(), ids)) if check else None
                if changed is not None and changed > 1:
                    raise ValueError(f"Inconsistent q=e=100 reference {name}: {changed}")
                summary.append(dict(route=route, method=name, n=len(y), correct=hits, pct=round(100*hits/len(y), 4),
                                    drift=float((vectors-clean[name]).square().mean()), changes=changed,
                                    **{k: float(v.mean()) for k, v in value.items() if k != "stats"}))
            for name, pred in preds.items():
                for baseline in (["extrapolated", "smooth_"+name[7:]] if name.startswith("extend_") else ["extrapolated"]):
                    if name != baseline:
                        comparisons.append(dict(route=route, method=name, baseline=baseline,
                                                **paired((pred == y).numpy(), (preds[baseline] == y).numpy(), ix)))
            columns = {k: v.tolist() for k, v in preds.items()}
            for i, sid in enumerate(ids):
                details.append(dict(route=route, sample=sid, label=int(y[i]), **{k: v[i] for k, v in columns.items()}))
            print(route, [r["correct"] for r in summary[-len(data):]], round(time.monotonic()-start, 1),
                  gpu_memory(device), flush=True)
    write_rows(DOC/"residual_controls.csv", summary)
    write_rows(DOC/"residual_controls_paired.csv", comparisons)
    write_rows(DOC/"residual_controls_items.csv", details)


if __name__ == "__main__":
    main(sys.argv[1])
