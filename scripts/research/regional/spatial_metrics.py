"""Diagnostic S and A maps. References only enter after the predictors run."""

import pandas as pd
import torch
import torch.nn.functional as F
from adaptive_inputs import inputs
from adaptive_protocol import references
from spatial_fit import fit_dir, load_evidence
from study import record
from train import config
from train_suspicion import load_suspicion

from advpur.research.regional import EPS, energy
from advpur.research.regional.routing import attention, resize
from advpur.research.regional.spatial import average_contrast
from advpur.research.sar_structure.collect_visuals import heatmap_centers, peak_recall


def smooth_mask(count, seed):
    """Heterogeneous support positive control. No loss, classifier or labels involved."""
    rng = torch.Generator().manual_seed(seed)
    noise = torch.randn((count, 1, 5, 5), generator=rng)
    field = F.interpolate(noise, size=(128, 128), mode="bicubic", align_corners=False)
    center = field.flatten(1).median(1).values.view(-1, 1, 1, 1)
    return ((field - center) / 0.65 + 0.5).clamp(0, 1)


def gaussian_brightness(x):
    axis = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(axis[:, None].square() + axis.square()) / 4.5)
    return F.conv2d((x - 0.70).clamp_min(0).pow(4), kernel[None, None], padding=5)


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)


def pearson(a, b):
    def center(x):
        return x - x.mean((-2, -1), keepdim=True)

    return cosine(center(a), center(b))


def top(x, frac):
    v = x.flatten(1)
    n = round(frac * v.shape[1])
    chosen = v.topk(n, dim=1).indices
    return torch.zeros_like(v).scatter(1, chosen, 1)


def peak_locations(x, radius=1.5, count=24):
    """At most count distinct raster peaks with disk non-maximum suppression."""
    h, w = x.shape[-2:]
    y = torch.arange(h, device=x.device)[:, None]
    z = torch.arange(w, device=x.device)[None, :]
    field = x[:, 0]
    peaks = []
    for _ in range(count):
        score, idx = field.flatten(1).max(1)
        point = torch.stack((idx % w, idx // w), dim=1)
        peaks.append(torch.where((score > 0)[:, None], point, -1))
        dx = z - point[:, 0, None, None]
        dy = y - point[:, 1, None, None]
        field = field.masked_fill(dx.square() + dy.square() <= radius**2, -torch.inf)
    return torch.stack(peaks, dim=1).cpu().numpy()


def correspondence(centers, field):
    # Restrict the ranked list to local maxima before applying disk suppression.
    local = field == F.max_pool2d(field, 3, 1, 1)
    pts = peak_locations(field * local)
    scores = [
        [peak_recall(ref, loc[loc[:, 0] >= 0], r) for r in [1, 3]]
        for ref, loc in zip(centers, pts, strict=True)
    ]
    return torch.tensor(scores, device=field.device).T


def scatter_metrics(field, baseline, reference, frac):
    selected = top(field, frac)
    stable = top(baseline, frac)
    heat = reference.flatten(1)
    return {
        "heat_cos": cosine(field, reference),
        "mass": (selected * heat).sum(1) / heat.sum(1),
        "stability": (selected * stable).sum(1) / selected.sum(1),
    }


def area_auc(score, true):
    # Compare inner, clearly active cells to clearly inactive ones. Omit the transition.
    s, t = score.flatten(1), true.flatten(1)
    diff = s[:, :, None] - s[:, None, :]
    valid = (t[:, :, None] > 0.9) & (t[:, None, :] < 0.1)
    n = valid.sum((1, 2))
    if not (n > 0).all():
        raise ValueError("No synthetic positive or negative cells")
    return (((diff > 0).float() + (diff == 0).float() / 2) * valid).sum((1, 2)) / n


def score_maps(out, name, y, ref, mask=None):
    obs = out[name]
    delta = y - ref
    true = F.avg_pool2d((delta / EPS).square(), 8).sqrt()
    metrics = {
        "score": obs.mean((1, 2, 3)),
        "true_rms": true.mean((1, 2, 3)),
        "true_spread": true.std((1, 2, 3), correction=0),
        "estimated_spread": obs.std((1, 2, 3), correction=0),
    }
    if name == "amplitude":
        metrics["rmse"] = (true - obs).square().mean((1, 2, 3)).sqrt()
    if not torch.equal(y, ref):
        metrics.update(
            corr=pearson(obs, true),
            coherent=pearson(obs, energy(delta)),
            overlap=(top(obs, 0.25) * top(true, 0.25)).sum(1) / 64,
        )
    if mask is not None:
        metrics["auc"] = area_auc(obs, F.avg_pool2d(mask, 8))
    return metrics


def add(rows, ids, seed, name, view, metrics):
    numbers = torch.stack(list(metrics.values()), 1)
    if not torch.isfinite(numbers).all():
        raise ValueError("Invalid diagnostic")
    for sid, vals in zip(ids, numbers.tolist(), strict=True):
        rows.append(
            dict(
                sample=sid, seed=seed, name=name, view=view, **dict(zip(metrics, vals))
            )
        )


def export(rows, out, stem):
    df = pd.DataFrame(rows)
    if df.duplicated(["sample", "seed", "name", "view"]).any():
        raise ValueError("Duplicated observation")
    df.to_csv(out / f"{stem}.csv", index=False)
    groups = df.drop(columns="sample").groupby(["seed", "name", "view"])
    table = groups.mean()
    table["n"] = groups.size()
    if table.n.min() != df["sample"].nunique():
        raise ValueError("Missing observations")
    table.to_csv(out / f"{stem}_summary.csv")
    print(
        table.loc[table.index.get_level_values(0).min()].round(4).to_string(),
        flush=True,
    )


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    s, root = fit_dir(cfg)
    stage = cfg["comparison"]["stage"]
    if stage not in ("validation", "primary"):
        raise ValueError("Expected paired observations")
    out = root / f"maps_{stage}"
    out.mkdir(exist_ok=True)
    clf, views, _, ids, meta = inputs(cfg, stage)
    heat, ref_hash = references(cfg, meta["split"], ids)
    raw = views["clean"]
    masks = smooth_mask(len(ids), s["mask_seed"])
    for key in ["pgd10"] if stage == "validation" else ["pgd", "autoattack"]:
        views[f"masked_{key}"] = torch.lerp(raw, views[key], masks)
    legacy, _, legacy_hash = load_suspicion(cfg)
    seeds = s["fit"]["seeds"]
    models = {seed: load_evidence(cfg, seed) for seed in seeds}
    meta.update(
        views=list(views),
        labels_sha256=ref_hash,
        ids=list(ids),
        hashes={seed: models[seed][1] for seed in seeds},
        legacy=legacy_hash,
        scope="map reliability, includes synthetic diagnostic inputs",
    )
    record(out / "protocol.json", meta)
    s_rows, a_rows, demo = [], [], {}
    axis = torch.linspace(-1, 1, 128, device="cuda")
    center = torch.exp(-4 * (axis[:, None].square() + axis.square()))[None, None]
    for i in range(0, len(ids), 48):
        sl = slice(i, i + 48)
        clean, truth = raw[sl].cuda(), heat[sl].cuda()
        centers = [heatmap_centers(item) for item in heat[sl, 0].numpy()]
        baseline = {}
        for name, values in views.items():
            x = values[sl].cuda()
            masked = name.startswith("masked")
            mask = masks[sl].cuda() if masked else None
            for seed, (model, _) in models.items():
                preds = model(x)
                if seed == s["evidence_seed"]:
                    preds["legacy"] = legacy(x).sigmoid()
                for key in preds.keys() - {"scatter"}:
                    metrics = score_maps(preds, key, x, clean, mask)
                    add(a_rows, ids[sl], seed, key, name, metrics)
                fields = {"scatter": preds["scatter"]}
                if seed == s["evidence_seed"]:
                    fields.update(
                        bright=gaussian_brightness(x),
                        intensity=x.pow(4),
                        contrast=average_contrast(x),
                        center=center.expand_as(x),
                        shift=fields["scatter"].roll((64, 64), (-2, -1)),
                        attention=resize(attention(clf, x), x.shape[-2:]),
                    )
                    if i % 192 == 0:
                        demo.setdefault(ids[i], {})[name] = {
                            k: v[0].cpu().clone()
                            for k, v in {
                                "x": x,
                                "heat": truth,
                                "mask": mask if masked else torch.zeros_like(x),
                                **preds,
                                **fields,
                            }.items()
                        }
                for key, field in fields.items():
                    if name == "clean":
                        baseline[seed, key] = field
                    metrics = scatter_metrics(
                        field, baseline[seed, key], truth, s["diagnostic_fraction"]
                    )
                    if not masked and key in (
                        "scatter",
                        "bright",
                        "intensity",
                        "contrast",
                    ):
                        metrics["r1"], metrics["r3"] = correspondence(centers, field)
                        metrics["raster_points"] = x.new_tensor(
                            [len(v) for v in centers]
                        )
                    add(s_rows, ids[sl], seed, key, name, metrics)
        print("maps", min(i + 48, len(ids)), flush=True)
    torch.save(demo, out / "examples.pt")
    export(s_rows, out, "scatter")
    export(a_rows, out, "contamination")


if __name__ == "__main__":
    main()
