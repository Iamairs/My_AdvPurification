"""Fit observation-only gates on PGD10 training pairs and assess old val coverage."""

import json

import pandas as pd
import torch
from adaptive_screen import setup
from study import model, record
from train import config, pairs

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint
from advpur.research.regional.gates import GateBank, fit_logistic, spectral_features


@torch.no_grad()
def collect(cfg, net, split):
    ds = pairs(cfg, split)
    original, perturbed, _, ids = zip(*ds)
    x = torch.stack(original)
    delta = torch.stack(perturbed) - x
    generator = torch.Generator().manual_seed(9572 if split == "train" else 9573)
    if delta.abs().max() > 8 / 255 + 2e-6:
        raise ValueError("Out of budget")
    items = {
        "clean": x,
        "pgd25": x + 0.25 * delta,
        "pgd50": x + 0.5 * delta,
        "pgd100": x + delta,
        "contrast": (1.06 * x - 0.02).clamp(0, 1),
        "dither": (x + torch.rand(x.shape, generator=generator).sub(0.5) / 255).clamp(
            0, 1
        ),
    }
    if split == "val":
        items.update(
            {
                "quantized50": ((x + 0.5 * delta) * 255).round() / 255,
                "gain": (x * 0.90).clamp(0, 1),
                "gaussian": (
                    x + torch.randn(x.shape, generator=generator) * 2 / 255
                ).clamp(0, 1),
            }
        )
    design = {}
    for name, v in items.items():
        rows = []
        for batch in v.split(64):
            img = batch.cuda()
            rows.append(
                torch.cat((net(img)[1].mean((-2, -1)), spectral_features(img)), 1).cpu()
            )
        design[name] = torch.cat(rows)
    return design, ids, dataset_fingerprint(ds.original)


def train(features):
    design = torch.cat(list(features.values()))
    labels = torch.cat(
        [torch.full((len(x),), int(k.startswith("pgd"))) for k, x in features.items()]
    )
    return {
        key: fit_logistic(v, labels)
        for key, v in [
            ("a", design[:, :1]),
            ("spectrum", design[:, 1:]),
            ("both", design),
        ]
    }


def gate_bank(cfg):
    _, root = setup(cfg)
    net, digest = model(cfg, cfg["regional"]["seeds"][0])
    payload = torch.load(root / "gates.pt", map_location="cpu", weights_only=True)
    if (
        payload["restorer"] != digest
        or payload["pairs"] != cfg["regional"]["pairs_sha256"]
    ):
        raise ValueError("Different gate supervision")
    return (
        GateBank(net, payload["params"], payload["bounds"])
        .eval()
        .requires_grad_(False)
        .cuda()
    )


def main():
    torch.set_num_threads(4)
    cfg = config()
    _, root = setup(cfg)
    net, digest = model(cfg, cfg["regional"]["seeds"][0])
    features, ids, train_data = collect(cfg, net, "train")
    params = train(features)
    old_path = resolve_path(cfg["gain"]["output"]) / "router.pt"
    old = torch.load(old_path, map_location="cpu", weights_only=True)
    bounds = torch.stack(
        [
            features["clean"][:, 0].quantile(0.95),
            features["pgd100"][:, 0].quantile(0.05),
        ]
    )
    torch.testing.assert_close(bounds, old["params"]["bounds"], atol=1e-5, rtol=1e-5)
    torch.save(
        {
            "params": params,
            "bounds": bounds,
            "restorer": digest,
            "pairs": cfg["regional"]["pairs_sha256"],
        },
        root / "gates.pt",
    )
    val, vids, val_data = collect(cfg, net, "val")
    if set(ids) & set(vids):
        raise ValueError("Shared observations")
    bank = gate_bank(cfg).cpu()
    rows = []
    for view, x in val.items():
        for key, g in bank.predict(x[:, :1], x[:, 1:]).items():
            rows.append(
                [
                    view,
                    key,
                    len(x),
                    g.mean().item(),
                    g.median().item(),
                    (g > 0.5).float().mean().item(),
                    g.quantile(0.05).item(),
                    g.quantile(0.95).item(),
                ]
            )
    df = pd.DataFrame(
        rows, columns=["view", "gate", "n", "mean", "median", "on", "p05", "p95"]
    )
    print(df.pivot(index="view", columns="gate", values="mean").round(4))
    print(df.pivot(index="view", columns="gate", values="on").round(4))
    df.to_csv(root / "gate_val.csv", index=False)
    record(
        root / "gates.json",
        {
            "config": cfg,
            "train": train_data,
            "val": val_data,
            "restorer": digest,
            "old_sha256": file_hash(old_path),
            "gates_sha256": file_hash(root / "gates.pt"),
            "views": list(features),
        },
    )
    print(json.dumps(bounds.tolist()))


if __name__ == "__main__":
    main()
