"""Select on old PGD10 val, then compare paired predictions on the previous cohort."""

import csv
import json
import time

import pandas as pd
import torch
from intervene import denoise, prior
from study import data, model, record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.gain import GainRouter, contrast, features, fit_effects
from advpur.research.regional.routing import allocate


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def diagnostics(router, val):
    b, c = router(val["features"].flatten(0, 1))[:2]
    prediction = contrast(
        torch.cat([b, c], 1), val["mask"].repeat_interleave(2, 0)
    ).reshape(-1, 2, 2)
    rows = []
    for view, est in zip(["clean", "pgd10"], prediction.unbind(1)):
        for name, p, y in zip(["benefit", "cost"], est.T, val["effects"].T):
            rows.append(
                {
                    "view": view,
                    "effect": name,
                    "n": len(p),
                    "corr": float(torch.corrcoef(torch.stack([p, y]))[0, 1]),
                    "same_sign": (p * y > 0).float().mean().item(),
                    "rmse": (p - y).square().mean().sqrt().item(),
                    "null_rmse": y.square().mean().sqrt().item(),
                }
            )
    return rows


def cohort(cfg, meta, views, y, ids, restorer):
    old = resolve_path(cfg["regional"]["output"])
    ref = read(old / "confirm.json")
    pilot = set(read(old / "ddim.json")["ids"])
    keep = [i for i, sid in enumerate(ids) if sid not in pilot]
    selected = [ids[i] for i in keep]
    for key in ["classifier", "data", "cache"]:
        if ref[key] != meta[key]:
            raise ValueError(f"Changed {key}")
    if (
        selected != ref["ids"]
        or sorted(pilot) != ref["excluded"]
        or len(set(selected)) != 2225
        or ref["restorer"] != restorer
        or ref["prior"] != cfg["regional"]["prior_sha256"]
        or ref["seeds"] != [cfg["gain"]["test_seed"]]
        or ref["batch"] != cfg["gain"]["batch"]
        or not ref["amp"]
        or ref["nfe"] != 9
    ):
        raise ValueError("Different evaluation protocol")
    base = pd.read_csv(old / "confirm.csv")
    base = base[base.method.isin(["uniform", "attention", "joint"])].copy()
    meta.update(
        ids=selected,
        excluded=sorted(pilot),
        baseline_sha256=file_hash(old / "confirm.csv"),
    )
    return {k: v[keep] for k, v in views.items()}, y[keep], selected, base


def score(pur, clf, x, y, noise, ref, w):
    z = denoise(pur, x, noise, w)
    if not z.isfinite().all():
        raise ValueError("Nonfinite DDIM")
    pred = clf(z).argmax(1)
    mse = (z - ref).square().mean((1, 2, 3))
    edit = (z - x).square().mean((1, 2, 3)).sqrt() * 255
    strength = 180 + 60 * w.mean((1, 2, 3))
    return torch.stack((y, pred, pred == y, mse, edit, strength), 1).cpu()


def check_replay(base, view, key, ids, values):
    old = base[(base.view == view) & (base.method == key)].set_index("sample").loc[ids]
    torch.testing.assert_close(
        values[:, :3],
        torch.tensor(old[["label", "pred", "correct"]].values).float(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        values[:, 3:], torch.tensor(old[["mse", "edit", "mean_T"]].values).float()
    )


def run(cfg, split, pur, net, digest, router, beta=None):
    g = cfg["gain"]
    root = resolve_path(g["output"])
    clf, views, y, ids, meta = data(cfg, split)
    validate = split == "val"
    if validate:
        seed = g["validation_seed"]
        methods = ["uniform", "attention", "benefit", "gated_attention"] + [
            f"gain_{b}" for b in g["cost_weights"]
        ]
    else:
        seed = g["test_seed"]
        views, y, ids, base = cohort(cfg, meta, views, y, ids, digest)
        methods = ["gain", "gated_attention", "benefit", "gain_shift"]
    meta.update(
        seeds=[seed],
        batch=g["batch"],
        amp=True,
        nfe=9,
        restorer=digest,
        beta=beta,
        variants=methods if validate else methods + ["uniform", "attention", "joint"],
        scope="fixed classifier transfer",
    )
    record(root / f"{split}.json", meta)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    start = time.monotonic()
    with (root / f"{split}.csv").open("w", encoding="utf8", newline="") as file:
        writer = csv.writer(file)
        columns = [
            "seed",
            "sample",
            "label",
            "view",
            "method",
            "pred",
            "correct",
            "mse",
            "edit",
            "mean_T",
            "gate",
        ]
        writer.writerow(columns)
        if not validate:
            writer.writerows(base.reindex(columns=columns).values)
        for i in range(0, len(ids), g["batch"]):
            sl = slice(i, i + g["batch"])
            ref = views["clean"][sl].cuda()
            noise = torch.randn(ref.shape, device="cuda", generator=rng)
            yy = y[sl].cuda()
            for view, v in views.items():
                x = v[sl].cuda()
                f = features(x, clf, net)
                b, c, gate = router(f)
                maps = router.allocations(f, x.shape[-2:], 1.0 if validate else beta)
                if validate:
                    for penalty in g["cost_weights"]:
                        maps[f"gain_{penalty}"] = allocate(
                            b - penalty * c, x.shape[-2:]
                        )
                elif i == 0:
                    for key in ["uniform", "attention"]:
                        check_replay(
                            base,
                            view,
                            key,
                            ids[sl],
                            score(pur, clf, x, yy, noise, ref, maps[key]),
                        )
                for key in methods:
                    values = score(pur, clf, x, yy, noise, ref, maps[key])
                    for sid, (label, pred, ok, m, e, t), a in zip(
                        ids[sl], values.tolist(), gate.flatten().tolist()
                    ):
                        writer.writerow(
                            [
                                seed,
                                sid,
                                int(label),
                                view,
                                key,
                                int(pred),
                                int(ok),
                                m,
                                e,
                                t,
                                a,
                            ]
                        )
            file.flush()
            print(
                split,
                min(i + g["batch"], len(ids)),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    df = pd.read_csv(root / f"{split}.csv")
    table = df.pivot(index=["method", "sample"], columns="view", values="correct")
    if table.isna().any().any() or len(table) != len(ids) * len(meta["variants"]):
        raise ValueError("Incomplete table")
    table["all"] = table.min(axis=1)
    counts = table.groupby("method").sum()
    print(counts, flush=True)
    return counts


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = config()
    g = cfg["gain"]
    root = resolve_path(g["output"])
    meta = read(root / "intervene.json")
    net, digest = model(cfg, cfg["regional"]["seeds"][0])
    if meta["config"] != cfg or meta["restorer"] != digest:
        raise ValueError("Different intervention protocol")
    params = fit_effects(
        torch.load(root / "train.pt", map_location="cpu", weights_only=True), g["ridge"]
    )
    router = GainRouter(**params)
    diag = diagnostics(
        router, torch.load(root / "val.pt", map_location="cpu", weights_only=True)
    )
    record(root / "diagnostics.json", diag)
    print(diag, params, flush=True)
    pur = prior(cfg)
    router.cuda()
    counts = run(cfg, "val", pur, net, digest, router)

    def rank(b):
        row = counts.loc[f"gain_{b}"]
        return row["all"], row.clean, row.pgd10, -b

    beta = max(g["cost_weights"], key=rank)
    print("locked beta", beta, flush=True)
    torch.save(
        {
            "params": params,
            "beta": beta,
            "restorer": digest,
            "prior": cfg["regional"]["prior_sha256"],
            "classifier": meta["classifier"],
        },
        root / "router.pt",
    )
    run(cfg, "test", pur, net, digest, router, beta)


if __name__ == "__main__":
    main()
