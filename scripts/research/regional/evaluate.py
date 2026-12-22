"""Score regional allocation, map reliability and paired image distortion."""

import time

import pandas as pd
import torch
import torch.nn.functional as F
from study import data, model, record
from train import config

from advpur.common.config import resolve_path
from advpur.research.regional import energy
from advpur.research.regional.routing import (
    allocate,
    attention,
    relative,
    restore,
    routes,
    structure,
)


def mean(x):
    return x.flatten(1).mean(1)


def top(field):
    flat = field.flatten(1)
    ix = flat.topk(flat.shape[1] // 4, dim=1).indices
    return torch.zeros_like(flat).scatter_(1, ix, 1).view_as(field)


def correlation(u, v):
    u, v = u.flatten(1), v.flatten(1)
    return F.cosine_similarity(u - u.mean(1, keepdim=True), v - v.mean(1, keepdim=True))


def margin(clf, x, y):
    logits = clf(x)
    return logits.gather(1, y[:, None]).squeeze(1) - logits.scatter(
        1, y[:, None], -torch.inf
    ).amax(1)


def map_checks(clf, ref, x, y, s, att, a, clean_maps):
    true = energy(x - ref)
    mask = top(a)
    stats = {
        "a_mean": mean(a),
        "target": mean(true),
        "a_corr": correlation(a, true),
        "a_hit": 4 * mean(mask * top(true)),
        "s_a_corr": correlation(s, a),
        "delta_rms_corr": correlation(a, F.avg_pool2d((x - ref).square(), 8).sqrt()),
    }
    blur = F.avg_pool2d(ref, 9, 1, 4, count_include_pad=False)
    base = margin(clf, ref, y)
    for k, field in [("s", s), ("att", att)]:
        high = top(field)
        stats[k + "_overlap"] = 4 * mean(high * top(clean_maps[k]))
        for tag, patch in [("high", high), ("low", top(-field))]:
            modified = torch.lerp(ref, blur, F.interpolate(patch, scale_factor=8))
            stats[k + "_" + tag] = base - margin(clf, modified, y)
    return stats


def regions(ref):
    # Offline appearance proxies. No hard labels enter the purifier.
    avg = F.avg_pool2d(ref, 7, 1, 3, count_include_pad=False)
    broad = F.avg_pool2d(avg, 15, 1, 7, count_include_pad=False)
    bright = ref > 0.72
    edge = (avg - broad).abs() > 0.065
    shadow = avg < 0.23
    weak = avg > 0.41
    region = torch.zeros_like(ref, dtype=torch.long)
    for j, m in enumerate([weak, shadow, edge, bright], 1):
        region[m] = j
    return [(region == k).float() for k in range(5)]


def accumulate(rows, seed, ids, view, values, **extra):
    matrix = torch.stack(list(values.values()), 1).cpu().numpy()
    rows.extend(
        dict(seed=seed, sample=sid, view=view, **extra, **dict(zip(values, v)))
        for sid, v in zip(ids, matrix)
    )


@torch.no_grad()
def main():
    cfg = config()
    torch.set_num_threads(4)
    r = cfg["regional"]
    out = resolve_path(r["output"])
    start = time.monotonic()
    for split in ("val", "test"):
        clf, views, labels, ids, meta = data(cfg, split)
        meta.update(weights={}, batch=64, scope="fixed classifier transfer")
        results, diagnostics = [], []
        for seed in r["seeds"]:
            net, digest = model(cfg, seed)
            meta["weights"][seed] = digest
            for i in range(0, len(ids), 64):
                sl = slice(i, i + 64)
                ref, y = views["clean"][sl].cuda(), labels[sl].cuda()
                masks = regions(ref)
                clean_maps = {"s": structure(ref), "att": attention(clf, ref)}
                for name, obs in views.items():
                    x = obs[sl].cuda()
                    d, a = net(x)
                    s, att = structure(x), attention(clf, x)
                    w = routes(s, a, att, x.shape[-2:])
                    stats = map_checks(clf, ref, x, y, s, att, a, clean_maps)
                    accumulate(diagnostics, seed, ids[sl], name, stats)
                    # This oracle uses a paired target only for an offline diagnostic.
                    w["oracle_energy"] = allocate(
                        relative(energy(x - ref)), x.shape[-2:]
                    )
                    outputs = {k: restore(x, d, v) for k, v in w.items()}
                    outputs.update(raw=x, full=(x - d).clamp(0, 1))
                    # Control for actual pre-clipping edit energy alongside mean strength.
                    change = (0.7 + 0.3 * w["joint"]) * d
                    scale = (
                        mean((0.7 * d).square())
                        / mean(change.square()).clamp_min(1e-16)
                    ).sqrt()
                    outputs["joint_equal_rms"] = (
                        x - change * scale[:, None, None, None]
                    ).clamp(0, 1)
                    for method, z in outputs.items():
                        pred = clf(z).argmax(1)
                        err = (z - ref).square()
                        values = {
                            "label": y,
                            "pred": pred,
                            "correct": pred == y,
                            "mse": mean(err),
                            "edit": mean((z - x).square()).sqrt() * 255,
                        }
                        if method in ("raw", "uniform", "joint", "A", "full"):
                            for key, m in zip(
                                ("clutter", "weak", "shadow", "edge", "bright"), masks
                            ):
                                values[key] = (err * m).flatten(1).sum(1)
                                values[key + "_n"] = m.flatten(1).sum(1)
                        accumulate(results, seed, ids[sl], name, values, method=method)
            print(split, seed, len(ids), round(time.monotonic() - start, 1), flush=True)
        frame = pd.DataFrame(results)
        frame[["correct", "pred", "label"]] = frame[
            ["correct", "pred", "label"]
        ].astype(int)
        frame.to_csv(out / f"{split}.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(out / f"{split}_maps.csv", index=False)
        record(out / f"{split}.json", meta)
        print(
            frame.groupby(["method", "view"]).correct.mean().unstack().round(4),
            flush=True,
        )


if __name__ == "__main__":
    main()
