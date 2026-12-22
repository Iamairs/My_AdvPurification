"""Training-only error prediction and old validation choice for a global VP/DDIM gate."""

import time

import numpy as np
import pandas as pd
import torch
from adaptive_gate_audit import auc
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from study import record
from train import config, pairs
from train_texture import load_texture

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint
from advpur.common.models.classifier import load_classifier
from advpur.research.regional.consistency import (
    CALLS,
    CANDIDATES,
    ConsistencyGate,
    feature_blocks,
    features_for,
    fit,
    response,
    transformed,
)


def setup(cfg):
    s = cfg["consistency"]
    if tuple(s["candidates"]) != CANDIDATES:
        raise ValueError("Unexpected error predictor set")
    root = resolve_path(s["output"])
    root.mkdir(parents=True, exist_ok=True)
    return s, root


def networks(cfg, classes):
    tex, digest = load_texture(cfg, cfg["texture"]["seeds"][0])
    main, info = load_classifier(
        cfg["paths"]["base_classifier"], "cuda", expected_classes=classes
    )
    second, ref = load_classifier(
        cfg["adaptive"]["source_classifier"], "cuda", expected_classes=classes
    )
    _, base = adaptive_setup(cfg)
    lock = read(base / "selection.json")
    if (
        lock["classifier"] != info["sha256"]
        or lock["model_hashes"]["texture"] != digest
    ):
        raise ValueError("Wrong target model")
    return (
        tex,
        main,
        second,
        {"texture": digest, "target": info["sha256"], "source": ref["sha256"]},
    )


def observations(ds, settings, split):
    x, z, y, ids = zip(*ds, strict=True)
    x, z = torch.stack(x), torch.stack(z)
    rng = torch.Generator(device="cpu").manual_seed(
        settings["noise_seed"] + int(split == "val")
    )
    views = {
        "clean": x,
        "gain": 0.9 * x,
        "dither": (x + (torch.rand(x.shape, generator=rng) - 0.5) / 255).clamp(0, 1),
        "gaussian": (x + torch.randn(x.shape, generator=rng) * 2 / 255).clamp(0, 1),
        "quarter": torch.lerp(x, z, 0.25),
        "half": torch.lerp(x, z, 0.5),
        "pgd10": z,
    }
    if list(views) != settings["training_views"] or len(set(ids)) != len(ids):
        raise ValueError("Inconsistent observation list")
    return views, torch.as_tensor(y, dtype=torch.long), list(ids)


@torch.no_grad()
def infer(views, y, ids, models, settings, include_second):
    tex, main, second = models
    batch = settings["batch"]
    features, entries = [], []
    begin = time.monotonic()
    for view, images in views.items():
        for i in range(0, len(y), batch):
            sl = slice(i, i + batch)
            x = images[sl].cuda()
            texture = tex(x)[0]
            logits = [main(x), second(x)]
            detail, moved = transformed(x, settings["correction"])
            model_list = [main, second] if include_second else [main]
            for pos, net in enumerate(model_list):
                values = feature_blocks(
                    texture,
                    logits[pos],
                    logits[1 - pos],
                    torch.stack([net(v) for v in detail]),
                    torch.stack([net(v) for v in moved]),
                )
                features.append(torch.cat(values, 1).cpu())
                preds = logits[pos].argmax(1).cpu().tolist()
                other = logits[1 - pos].argmax(1).cpu().tolist()
                entries.extend(
                    [sid, view, int(label), pred, alternate, pos]
                    for sid, label, pred, alternate in zip(
                        ids[sl], y[sl], preds, other, strict=True
                    )
                )
        print(view, round(time.monotonic() - begin, 1), flush=True)
    frame = pd.DataFrame(
        entries, columns=["sample", "view", "label", "pred", "other", "second"]
    )
    frame["wrong"] = (frame.pred != frame.label).astype(int)
    matrix = torch.cat(features)
    if (
        len(matrix) != len(y) * len(views) * (1 + int(include_second))
        or not matrix.isfinite().all()
        or frame.duplicated(["sample", "view", "second"]).any()
    ):
        raise ValueError("Invalid classifier features")
    return frame, list(matrix.split([1, 3, 4, 4, 4], 1))


def evaluate(frame, blocks, weights):
    data = frame.copy()
    data["base"] = blocks[0].flatten().sigmoid().numpy()
    for name in weights:
        pred, score = response(features_for(blocks, name), **weights[name])
        data[name] = pred.numpy()
        data["risk_" + name] = score.sigmoid().numpy()
        if (data[name] < data.base).any() or data[name].max() > 1.000001:
            raise ValueError("Invalid gate")
    return data


def summarize(df, weights):
    metrics = []
    for view, part in df.groupby("view"):
        for name in ("base", *weights):
            raw = part[name]
            raise_by = raw - part.base
            wrong = part.wrong == 1
            cue = part["risk_" + name] if name != "base" else part.base
            auc_error = (
                auc(cue[wrong], cue[~wrong])
                if wrong.any() and (~wrong).any()
                else np.nan
            )
            metrics.append(
                [
                    view,
                    name,
                    len(part),
                    int(wrong.sum()),
                    part.wrong.mean(),
                    (part.other == part.label).mean(),
                    (part.pred != part.other).mean(),
                    raw.mean(),
                    raise_by.mean(),
                    raise_by[wrong].mean(),
                    raise_by[~wrong].mean(),
                    auc_error,
                ]
            )
    return pd.DataFrame(
        metrics,
        columns=[
            "view",
            "method",
            "n",
            "wrong",
            "error_rate",
            "aux_accuracy",
            "disagree",
            "level",
            "added",
            "added_wrong",
            "added_correct",
            "error_auc",
        ],
    )


def choose(table):
    rows = []
    for name in CANDIDATES:
        d = table[table.method == name].set_index("view")
        scores = d.loc[["quarter", "half", "pgd10"]]
        if (scores.wrong == 0).any():
            raise ValueError("Selection requires errors in every validation level")
        rows.append(
            [name, d.loc["clean", "added"], scores.added_wrong.mean(), CALLS[name]]
        )
    rank = pd.DataFrame(rows, columns=["name", "clean_increase", "on_errors", "calls"])
    first = rank[rank.name != "two"]
    valid = first[first.clean_increase <= 0.06]
    if valid.empty:
        pick = first.sort_values(["clean_increase", "calls"]).iloc[0]
    else:
        pick = valid.sort_values(["on_errors", "calls"], ascending=[False, True]).iloc[
            0
        ]
    return pick["name"], rank


def load_cues(cfg, device="cuda"):
    settings, root = setup(cfg)
    frozen = read(root / "selection.json")
    params = torch.load(root / "fit.pt", weights_only=True, map_location="cpu")
    expected = dict(settings)
    expected.pop("stage")
    if (
        frozen["weights"] != file_hash(root / "fit.pt")
        or frozen["predictions"] != file_hash(root / "val.csv")
        or frozen["settings"] != expected
        or frozen["pairs"] != cfg["regional"]["pairs_sha256"]
    ):
        raise ValueError("Changed gate calibration")
    return {
        key: ConsistencyGate(key, value, settings["correction"]).eval().to(device)
        for key, value in params.items()
    }, frozen


def main():
    torch.set_num_threads(3)
    cfg = config()
    s, root = setup(cfg)
    if s["stage"] != "fit":
        raise ValueError("No access to test data in this stage")
    datasets = {k: pairs(cfg, k) for k in ("train", "val")}
    train = datasets["train"]
    tex, main, other, hashes = networks(cfg, train.original.classes)
    if hashes["source"] != train.manifest["recipe"]["attack_classifier"]["sha256"]:
        raise ValueError("Different paired source classifier")
    if (root / "selection.json").exists():
        _, selection = load_cues(cfg)
        if selection["networks"] != hashes:
            raise ValueError("Different classifiers")
        print("existing calibration", selection["chosen"])
        return
    meta = {
        "networks": hashes,
        "cfg": cfg,
        "scope": "fit train, choose val only",
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }
    training = set()
    for split, ds in datasets.items():
        views, y, ids = observations(ds, s, split)
        if training.intersection(ids) or len(ids) != (
            2334 if split == "train" else 413
        ):
            raise ValueError("Invalid training or validation split")
        meta[split] = {"ids": ids, "data": dataset_fingerprint(ds.original)}
        if split == "train":
            training.update(ids)
        frame, blocks = infer(views, y, ids, (tex, main, other), s, split == "train")
        if split == "train":
            clean = torch.from_numpy(
                ((frame.view == "clean") & (frame.second == 0)).to_numpy(copy=True)
            )
            target = torch.from_numpy(frame.wrong.to_numpy(copy=True))
            weights = {
                name: fit(
                    features_for(blocks, name),
                    target,
                    clean,
                    penalty=s["penalty"],
                    fraction=s["fraction"],
                )
                for name in CANDIDATES
            }
            torch.save(weights, root / "fit.pt")
        values = evaluate(frame, blocks, weights)
        values.to_csv(root / f"{split}.csv", index=False)
        result = summarize(values[values.second == 0], weights)
        result.to_csv(root / f"{split}_summary.csv", index=False)
        if split == "train":
            check = result[(result.view == "clean") & (result.method != "base")]
            if (check.added - s["fraction"]).abs().max() > 2e-6:
                raise ValueError("Changed calibration budget")
    chosen, rank = choose(result)
    record(root / "protocol.json", meta)
    settings = dict(s)
    settings.pop("stage")
    record(
        root / "selection.json",
        {
            "chosen": chosen,
            "networks": hashes,
            "pairs": cfg["regional"]["pairs_sha256"],
            "weights": file_hash(root / "fit.pt"),
            "predictions": file_hash(root / "val.csv"),
            "settings": settings,
            "rank": rank.to_dict(orient="records"),
        },
    )
    loaded, lock = load_cues(cfg)
    with torch.no_grad():
        obs = views["clean"][: s["batch"]].cuda()
        for name, gate in loaded.items():
            actual = gate(obs, tex, main, other).flatten().cpu().numpy()
            expected = values[(values.view == "clean") & (values.second == 0)][
                name
            ].values[: len(obs)]
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    print(rank.round(5).to_string(index=False), flush=True)
    print("selected", lock["chosen"], flush=True)
    files = [
        root / "fit.pt",
        root / "protocol.json",
        root / "selection.json",
        *[root / f"{k}{suffix}.csv" for k in datasets for suffix in ("", "_summary")],
    ]
    (root / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
