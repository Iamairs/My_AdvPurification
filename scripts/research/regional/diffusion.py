"""Fixed-budget, paired DDIM comparison. No adaptive robustness claim."""

import csv
import json
import time

import torch
from study import data, model, record
from train import config

from advpur.common.config import resolve_path
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.research.regional import energy
from advpur.research.regional.routing import (
    allocate,
    attention,
    regional_ddim,
    relative,
    routes,
    structure,
)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = config()
    r = cfg["regional"]
    out = resolve_path(r["output"])
    confirm = r.get("confirm", False)
    batch = 48 if confirm else 12
    tag = "confirm" if confirm else "ddim"
    clf, views, labels, ids, meta = data(
        cfg, "test", None if confirm else r["ddim_per_class"]
    )
    if confirm:
        pilot = json.loads((out / "ddim.json").read_text(encoding="utf8"))
        excluded = set(pilot["ids"])
        keep = [i for i, sid in enumerate(ids) if sid not in excluded]
        if len(keep) + len(excluded) != len(ids) or len(excluded) != 200:
            raise ValueError("Pilot IDs must be present exactly once")
        ids = [ids[i] for i in keep]
        labels = labels[keep]
        views = {k: v[keep] for k, v in views.items()}
        meta.update(ids=ids, excluded=sorted(excluded))
    net, digest = model(cfg, r["seeds"][0])
    backbone, process, info = load_diffusion(cfg, torch.device("cuda"))
    if info["sha256"] != r["prior_sha256"]:
        raise ValueError("Wrong prior")
    sampling = dict(
        cfg["purification"],
        sampler="ddim",
        noise_steps=240,
        sampling_steps=9,
        ddim_eta=0.0,
    )
    pur = DiffusionPurifier(
        backbone, process, cfg["diffusion"]["model"], sampling
    ).eval()
    variants = ("uniform", "attention", "protect", "emphasize", "A", "joint", "shift")
    seeds = r["ddim_seeds"]
    if confirm:
        backbone.to(memory_format=torch.channels_last)
        variants = (
            "uniform",
            "attention",
            "A",
            "joint",
            "joint_att",
            "shift",
            "oracle_energy",
        )
        seeds = [8741]
    meta.update(
        seeds=seeds,
        amp=confirm,
        prior=info["sha256"],
        restorer=digest,
        variants=variants,
        grid=[240, 210, 180, 150, 120, 90, 60, 30, 1],
        nfe=9,
        sample_seed=8173,
        batch=batch,
        scope="fixed classifier transfer",
    )
    record(out / f"{tag}.json", meta)
    start = time.monotonic()
    with (out / f"{tag}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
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
            ]
        )
        for seed in seeds:
            rng = torch.Generator(device="cuda").manual_seed(seed)
            for i in range(0, len(ids), batch):
                sl = slice(i, i + batch)
                ref = views["clean"][sl].cuda()
                noise = torch.randn(ref.shape, device="cuda", generator=rng)
                y = labels[sl].cuda()
                for name, inputs in views.items():
                    x = inputs[sl].cuda()
                    a, att = net(x)[1], attention(clf, x)
                    allocations = routes(structure(x), a, att, x.shape[-2:])
                    if confirm:
                        allocations["joint_att"] = routes(att, a, att, x.shape[-2:])[
                            "joint"
                        ]
                        allocations["oracle_energy"] = allocate(
                            relative(energy(x - ref)), x.shape[-2:]
                        )
                    for method in variants:
                        w = allocations[method]
                        with torch.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=confirm
                        ):
                            z = regional_ddim(pur, x, noise, w)
                        if not torch.isfinite(z).all():
                            raise ValueError("Nonfinite DDIM")
                        pred = clf(z).argmax(1)
                        mse = (z - ref).square().mean((1, 2, 3))
                        edit = (z - x).square().mean((1, 2, 3)).sqrt() * 255
                        strength = 180 + 60 * w.mean((1, 2, 3))
                        values = torch.stack(
                            (y, pred, pred == y, mse, edit, strength), 1
                        ).tolist()
                        for sid, (target, p, ok, m, e, t) in zip(ids[sl], values):
                            writer.writerow(
                                [
                                    seed,
                                    sid,
                                    int(target),
                                    name,
                                    method,
                                    int(p),
                                    int(ok),
                                    m,
                                    e,
                                    t,
                                ]
                            )
                f.flush()
                print(
                    seed,
                    min(i + batch, len(ids)),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    main()
