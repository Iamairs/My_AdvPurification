"""Offline attribution: exact permutations of fixed reference-based regions."""

import time

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_screen import setup
from adaptive_stats import bootstrap
from evaluate import regions
from spatial_anchor import existing_image
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.attribution import (
    blend_masks,
    decompose,
    hybrids,
    indicators,
)


def collect(cfg):
    _, root = setup(cfg)
    source = root / "primary"
    out = root / "attribution"
    out.mkdir(exist_ok=True)
    meta = read(source / "protocol.json")
    seed = meta["seeds"][0]
    clf, views, y, ids, info = inputs(cfg, "primary")
    if any(info[k] != meta[k] for k in ("classifier", "cache", "data", "ids")):
        raise ValueError("Unexpected primary inputs")
    heat, digest = references(cfg, "test", ids)
    if digest != meta["labels_sha256"]:
        raise ValueError("Unexpected offline reference")
    pred = pd.read_csv(source / f"pred_{seed}.csv")
    endpoints = ["uniform", "attention"]
    data = {}
    for view in views:
        for name in endpoints:
            path = existing_image(source, seed, view, name)
            if path is None:
                raise ValueError("This offline procedure needs both saved endpoints")
            x = np.load(path, allow_pickle=False)
            if (
                x.shape != (len(ids), 1, 128, 128)
                or x.dtype != np.float32
                or not np.isfinite(x).all()
            ):
                raise ValueError("Invalid saved output")
            data[view, name] = torch.from_numpy(x)
    specification = {
        "regions": ["background", "weak", "dark", "edge", "bright"],
        "relax": ["other", "scatter"],
        "widths": [1, 5],
        "endpoints": endpoints,
        "views": list(views),
        "ids": list(ids),
        "seed": seed,
        "classifier": meta["classifier"],
        "source": file_hash(source / "protocol.json"),
        "images": file_hash(source / f"images_{seed}/manifest.json"),
        "reference": digest,
        "usage": "offline Shapley analysis on fixed endpoints, never for inference or selection",
    }
    record(out / "protocol.json", specification)
    template = pred.pivot(index=["sample", "view"], columns="method", values="pred")
    start = time.monotonic()
    for basis in ("regions", "relax"):
        k = len(specification[basis])
        bits = indicators(k, device="cuda")
        for width in specification["widths"]:
            arrays = []
            for i in range(0, len(ids), meta["batch"]):
                sl = slice(i, i + meta["batch"])
                x = views["clean"][sl].cuda()
                if basis == "regions":
                    masks = torch.cat(regions(x), 1)
                else:
                    # Radius of 3 px around any reference center, using sigma=1.5.
                    selected = (heat[sl].cuda() >= np.exp(-2)).float()
                    masks = torch.cat([1 - selected, selected], 1)
                masks = blend_masks(masks, width)
                torch.testing.assert_close(masks.sum(1), torch.ones_like(x[:, 0]))
                areas = masks.mean((-2, -1))
                outcomes = []
                captured = []
                for j, view in enumerate(views):
                    z1, z2 = [data[view, key][sl].cuda() for key in endpoints]
                    predictions = []
                    for subset in bits.split(4):
                        hybrid = hybrids(z1, z2, masks, subset)
                        logits = clf(hybrid.flatten(0, 1)[:, None])
                        predictions.append(logits.view(len(x), len(subset), -1))
                    logits = torch.cat(predictions, 1)
                    pred = logits.argmax(-1)
                    labels = y[sl].cuda()[:, None]
                    correct = (pred == labels).double()
                    targets = labels.expand_as(pred)[:, :, None]
                    true_value = logits.gather(-1, targets).squeeze(-1)
                    second = logits.scatter(-1, targets, -torch.inf).amax(-1)
                    margin = (true_value - second).double()
                    expected = template.xs(view, level="view").loc[
                        list(ids[sl]), endpoints
                    ]
                    if not np.array_equal(
                        pred[:, [0, -1]].cpu().numpy(), expected.to_numpy()
                    ):
                        raise ValueError("Endpoint class changed")
                    outcomes.extend((correct, margin))
                    captured.append(correct)
                outcomes.append(torch.stack(captured).amin(0))
                values = torch.stack(outcomes, 1)
                if not values.isfinite().all():
                    raise ValueError("Nonfinite measurements")
                arrays.append((areas.cpu(), values.cpu()))
                if (i // meta["batch"]) % 12 == 0:
                    print(
                        basis, width, i, round(time.monotonic() - start, 1), flush=True
                    )
            area, values = [torch.cat(v) for v in zip(*arrays)]
            np.savez_compressed(
                out / f"{basis}_{width}.npz", area=area.numpy(), values=values.numpy()
            )
    return out, specification, root


def summarize(out, spec, base):
    rows = []
    observations = []
    margins = []
    ids = spec["ids"]
    angles = pd.read_csv(base / "azimuths.csv", index_col="sample").loc[ids]
    for basis in ("regions", "relax"):
        names = spec[basis]
        for width in spec["widths"]:
            with np.load(out / f"{basis}_{width}.npz", allow_pickle=False) as src:
                values = torch.from_numpy(src["values"])
                area = src["area"]
            if values.shape != (len(ids), 7, 2 ** len(names)) or area.shape != (
                len(ids),
                len(names),
            ):
                raise ValueError("Incomplete coalitions")
            contributions = decompose(values, len(names))
            torch.testing.assert_close(
                contributions.sum(-1),
                values[:, :, -1] - values[:, :, 0],
                rtol=0,
                atol=1e-9,
            )
            block = contributions[:, [0, 2, 4, 6]].numpy() * 100
            sectors = angles.az.to_numpy() // 30
            ci = bootstrap(
                block.reshape(len(ids), -1), angles["class"].to_numpy(), sectors
            )
            ci = ci.reshape(4, len(names), 2)
            for j, view in enumerate([*spec["views"], "all"]):
                for i, name in enumerate(names):
                    col = block[:, j, i]
                    rows.append(
                        [
                            basis,
                            width,
                            view,
                            name,
                            len(ids),
                            area[:, i].mean() * 100,
                            col.sum() / 100,
                            col.mean(),
                            *ci[j, i],
                            np.abs(col).mean(),
                        ]
                    )
                    if j < 3:
                        margins.append(
                            [
                                basis,
                                width,
                                view,
                                name,
                                len(ids),
                                contributions[:, 2 * j + 1, i].mean().item(),
                            ]
                        )
                    alone = values[:, 2 * j, 1 << i] - values[:, 2 * j, 0]
                    remove = values[:, 2 * j, -1] - values[:, 2 * j, -1 - (1 << i)]
                    observations.append(
                        [basis, width, view, name, int(alone.sum()), int(remove.sum())]
                    )
    table = pd.DataFrame(
        rows,
        columns=[
            "partition",
            "width",
            "view",
            "region",
            "n",
            "area_percent",
            "equivalent_images",
            "delta_pp",
            "lo30",
            "hi30",
            "mean_abs_pp",
        ],
    )
    table.to_csv(out / "contributions.csv", index=False)
    pd.DataFrame(
        observations,
        columns=["partition", "width", "view", "region", "alone_net", "last_net"],
    ).to_csv(out / "contexts.csv", index=False)
    pd.DataFrame(
        margins, columns=["partition", "width", "view", "region", "n", "mean_margin"]
    ).to_csv(out / "margins.csv", index=False)
    print(table[table.view == "all"].round(3).to_string(index=False))
    files = (
        sorted(out.glob("*.csv")) + sorted(out.glob("*.npz")) + [out / "protocol.json"]
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    with torch.no_grad():
        summarize(*collect(config()))
