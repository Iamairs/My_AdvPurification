"""Evaluate observed feature change as an alternative target for spatial suspicion."""

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from drift_fit import load_drift, setup
from spatial_fit import load_evidence
from study import record
from train import config
from train_suspicion import load_suspicion
from train_texture import load_texture

from advpur.common.artifacts import file_hash
from advpur.research.regional.drift import (
    average16,
    observed_attention,
    relative_error,
    stages,
)
from advpur.research.regional.spatial import average


def centered(v):
    v = v.flatten(1).double()
    return v - v.mean(1, keepdim=True)


def corr(v, d):
    # A constant ranking gives no within-chip localization.
    return torch.nn.functional.cosine_similarity(v, d, dim=1, eps=1e-7)


def overlap(a, b):
    # Ties at the 25% threshold share the remaining mass equally.
    def included(m):
        k = m.size(1) // 4
        t = m.topk(k).values[:, -1:]
        definite = (m > t).double()
        ties = m == t
        return definite + ties.double() * (
            k - definite.sum(1, keepdim=True)
        ) / ties.sum(1, keepdim=True)

    return (included(a) * included(b)).sum(1) / (a.size(1) // 4)


def evaluate(scores, true, amp):
    axis = torch.stack([centered(scores[k]) for k in ("attention", "center")], 2)
    projection = torch.linalg.pinv(axis)

    def residual(v):
        vv = v.unsqueeze(-1)
        return (vv - axis @ (projection @ vv)).squeeze(-1)

    delta = centered(true)
    diff = residual(delta)
    metrics = {}
    for name, v in scores.items():
        raw = centered(v)
        metrics[name] = {
            "level": v.flatten(1).mean(1),
            "std": raw.std(dim=1, correction=0),
            "corr": corr(raw, delta),
            "partial": corr(residual(raw), diff),
            "overlap": overlap(raw, delta),
            "rms_corr": corr(raw, centered(amp)),
            "target_mean": true.flatten(1).mean(1),
            "target_std": delta.std(dim=1, correction=0),
        }
    return metrics


def verify_selection(base, cfg):
    root = base / "validation"
    lock = read(root / "selection.json")
    if (
        lock["method"] not in cfg["drift"]["scores"]
        or lock["model"] != file_hash(base / "drift.pt")
        or lock["predictions"] != file_hash(root / "metrics.csv")
        or lock["fit"] != file_hash(base / "fit.json")
        or lock["classifier"] != cfg["classifier"]["sha256"]
    ):
        raise ValueError("Changed validation predictions")
    return lock


@torch.no_grad()
def main():
    cfg = config()
    s, base = setup(cfg)
    stage = s["stage"]
    if stage not in ("validation", "primary"):
        raise ValueError("Expected a validation or primary comparison")
    if stage == "primary":
        verify_selection(base, cfg)
    out = base / stage
    out.mkdir(exist_ok=True)
    _, common = adaptive_setup(cfg)
    policy = read(common / "selection.json")
    clf, views, _, ids, meta = inputs(cfg, stage)
    model, digest = load_drift(cfg)
    spatial, shash = load_evidence(cfg)
    suspect, _, local_hash = load_suspicion(cfg)
    tex, texture_hash = load_texture(cfg, cfg["texture"]["seeds"][0])
    if (
        policy["model_hashes"]["local"] != local_hash
        or policy["model_hashes"]["texture"] != texture_hash
        or policy["classifier"] != meta["classifier"]
        or set(ids) & set(read(base / "fit.json")["ids"])
    ):
        raise ValueError("Changed evidence or data leakage")
    meta.update(
        ids=list(ids),
        stage=stage,
        views=list(views),
        fit=file_hash(base / "fit.json"),
        drift=digest,
        spatial=shash,
        local=local_hash,
        texture=texture_hash,
        batch=s["batch"],
        scope="paired feature change as an offline diagnostic only",
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    p = out / "protocol.json"
    if p.exists() and read(p) != meta:
        raise ValueError("Changed drift evaluation protocol")
    record(p, meta)
    axis = torch.linspace(-1, 1, 16, device="cuda")
    center = torch.exp(-4 * (axis[:, None].square() + axis.square()))
    rows = []
    identities = []
    examples = {}
    depth = []
    for i in range(0, len(ids), s["batch"]):
        sl = slice(i, i + s["batch"])
        clean = views["clean"][sl].cuda()
        truth = stages(clf, clean)
        for view, tensor in views.items():
            x = tensor[sl].cuda()
            feat = stages(clf, x)
            h = observed_attention(feat)
            maps = spatial(x)
            e = model(feat)
            scores = {
                **e,
                "attention": h,
                "center": center[None, None].expand_as(h),
                "support": maps["support"],
                "amplitude": maps["amplitude"],
                "scatter": torch.nn.functional.avg_pool2d(maps["scatter"], 8),
                "dark": torch.nn.functional.avg_pool2d(
                    ((0.23 - average(x, 7)) / 0.025).sigmoid(), 8
                ),
                "local": suspect(x).sigmoid(),
                "texture": tex(x)[1],
            }
            # The only use of the clean member is to form the labels below.
            levels = [relative_error(v, u) for v, u in zip(feat, truth, strict=True)]
            target = average16(levels)
            amp = torch.nn.functional.avg_pool2d((x - clean).square(), 8).sqrt()
            metrics = evaluate(scores, target, amp)
            untouched = (x == clean).flatten(1).all(dim=1)
            flat_amp = amp.flatten(1).std(dim=1, correction=0) == 0
            for sid, flags in zip(
                ids[sl], torch.stack([untouched, flat_amp], 1).tolist(), strict=True
            ):
                identities.append([sid, view, *flags])
            if i % (4 * s["batch"]) == 0:
                examples.setdefault(ids[i], {})[view] = {
                    k: v[0].detach().cpu().clone()
                    for k, v in {
                        "input": x,
                        "truth": target,
                        "rms": amp,
                        **scores,
                    }.items()
                }
            for level, v in enumerate(levels, 1):
                z = v.flatten(1)
                for sid, pair in zip(
                    ids[sl],
                    torch.stack([z.mean(1), z.std(1, correction=0)], 1).tolist(),
                    strict=True,
                ):
                    depth.append([sid, view, level, *pair])
            for name, m in metrics.items():
                vals = torch.stack(list(m.values()), 1)
                if not vals.isfinite().all():
                    raise ValueError("Invalid diagnostics")
                rows.extend(
                    [sid, view, name, *row]
                    for sid, row in zip(ids[sl], vals.tolist(), strict=True)
                )
    df = pd.DataFrame(rows, columns=["sample", "view", "method", *m])
    if (
        len(df) != len(ids) * len(views) * len(scores)
        or df.duplicated(["sample", "view", "method"]).any()
        or df.loc[df.view == "clean", "target_mean"].abs().max() > 1e-5
    ):
        raise ValueError("Invalid rows or clean target alignment")
    identity = pd.DataFrame(
        identities, columns=["sample", "view", "untouched", "constant_rms"]
    )
    obs = df.merge(identity, how="left", on=["sample", "view"], validate="many_to_one")
    if (
        len(identity) != len(ids) * len(views)
        or not obs.loc[obs.view == "clean", "untouched"].all()
        or not (obs.untouched == (obs.target_std == 0)).all()
        or (obs.loc[obs.untouched, "target_mean"] != 0).any()
    ):
        raise ValueError("Constant feature targets do not match unchanged pixels")
    counts = identity.groupby("view").agg(
        total=("sample", "size"),
        unchanged=("untouched", "sum"),
        flat_rms=("constant_rms", "sum"),
    )
    counts["drift_n"] = counts.total - counts.unchanged
    counts["rms_n"] = counts.total - counts.flat_rms
    counts.to_csv(out / "denominators.csv")
    print(counts.to_string(), flush=True)
    df.loc[obs.untouched, ["corr", "partial", "overlap"]] = np.nan
    df.loc[obs.constant_rms, "rms_corr"] = np.nan
    df.to_csv(out / "metrics.csv", index=False)
    agg = df.groupby(["view", "method"]).mean(numeric_only=True)
    agg.to_csv(out / "summary.csv")
    layer = pd.DataFrame(depth, columns=["sample", "view", "layer", "mean", "std"])
    layer.groupby(["view", "layer"]).mean(numeric_only=True).to_csv(out / "layers.csv")
    torch.save(examples, out / "examples.pt")
    print(agg.round(4).to_string(), flush=True)
    if stage == "validation":
        rank = (
            df.loc[(df.view != "clean") & df.method.isin(s["scores"])]
            .groupby("method")[["corr", "partial"]]
            .mean()
            .sort_values(["corr", "partial"], ascending=False)
        )
        chosen = rank.index[0]
        record(
            out / "selection.json",
            {
                "method": chosen,
                "rank": rank.to_dict(orient="index"),
                "model": digest,
                "fit": meta["fit"],
                "classifier": meta["classifier"],
                "predictions": file_hash(out / "metrics.csv"),
            },
        )
        print("chosen", chosen, flush=True)
    files = (
        sorted(out.glob("*.csv")) + sorted(out.glob("*.json")) + [out / "examples.pt"]
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    main()
