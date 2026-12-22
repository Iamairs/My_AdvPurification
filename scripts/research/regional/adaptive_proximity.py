"""Owen decomposition of the five existing Shapley groups by scattering proximity."""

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
    indicators,
    split_contributions,
)


def neighborhood(heat, radius):
    """Near a rasterized scatter center, based only on the offline reference."""
    # A reference pixel above 0.85 is less than one pixel from a fitted center.
    # A 16 px disk covers 2 blocks of the legacy attention representation.
    axis = torch.arange(-radius, radius + 1, device=heat.device)
    disk = axis[:, None].square() + axis.square() <= radius**2
    density = torch.nn.functional.conv2d(
        (heat > 0.85).float(), disk[None, None].float(), padding=radius
    )
    return (density > 0.5).float()


def coalition_values(clf, x, y, labels, masks, subset):
    # Subset indices consist of the current player turned on once and off once
    # per predecessor. Blending a partial group cannot produce a full endpoint.
    b, n = len(x), subset.shape[0]
    w = (subset @ masks.flatten(2)).reshape(b, n, *x.shape[2:]).clamp(0, 1)
    image = torch.lerp(x, y, w)
    logits = clf(image.flatten(0, 1)[:, None]).view(b, n, -1)
    if not logits.isfinite().all():
        raise ValueError("Nonfinite hybrid")
    return logits.argmax(-1) == labels[:, None]


def split_values(clf, images, masks, labels, j, width):
    bits = indicators(5, device=labels.device)
    subsets = bits[bits[:, j] == 0]
    both = torch.cat([subsets, subsets[:, j : j + 1]], 1).repeat_interleave(2, 0)
    both[::2, j] = 1
    both[1::2, -1] = 1
    blocks = []
    for subset in both.split(4):
        correct = torch.stack(
            [coalition_values(clf, x, y, labels, masks, subset) for x, y in images], 1
        )
        outcomes = torch.cat([correct, correct.all(1, keepdim=True)], 1)
        blocks.append(outcomes)
    return torch.cat(blocks, -1).reshape(len(labels), 4, 16, 2)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    _, base = setup(cfg)
    root = base / "attribution"
    out = root / "proximity"
    out.mkdir(exist_ok=True)
    spec = read(root / "protocol.json")
    cohort = read(base / "primary/protocol.json")
    clf, views, y, ids, meta = inputs(cfg, "primary")
    heat, digest = references(cfg, "test", ids)
    if (
        spec["ids"] != list(ids)
        or digest != spec["reference"]
        or spec["classifier"] != meta["classifier"]
        or list(views) != spec["views"]
    ):
        raise ValueError("Different primary sample set")
    seed = spec["seed"]
    data = {
        (view, method): torch.from_numpy(
            np.load(
                existing_image(base / "primary", seed, view, method), allow_pickle=False
            )
        )
        for view in views
        for method in spec["endpoints"]
    }
    radius = 16
    angles = pd.read_csv(base / "azimuths.csv", index_col="sample").loc[list(ids)]
    config_info = {
        "parent": file_hash(root / "protocol.json"),
        "radius": radius,
        "threshold": 0.85,
        "seed": seed,
        "groups": spec["regions"],
        "usage": "offline Owen value",
        "source": {},
    }
    batch = cohort["batch"]
    rows = []
    start = time.monotonic()
    for width in spec["widths"]:
        file = root / f"regions_{width}.npz"
        config_info["source"][str(width)] = file_hash(file)
        with np.load(file, allow_pickle=False) as observed:
            values = torch.from_numpy(observed["values"])[:, [0, 2, 4, 6]]
        if values.shape != (len(ids), 4, 32):
            raise ValueError("Parent observations incomplete")
        parent = decompose(values, 5)
        for j, region in enumerate(spec["regions"]):
            dest = out / f"{region}_{width}.npz"
            partial = []
            areas = []
            for i in range(0, len(ids), batch):
                sl = slice(i, i + batch)
                near = neighborhood(heat[sl].cuda(), radius)
                parts = regions(views["clean"][sl].cuda())
                original = parts[j]
                parts[j] = original * near
                parts.append(original * (1 - near))
                masks = blend_masks(torch.cat(parts, 1), width)
                torch.testing.assert_close(masks.sum(1), torch.ones_like(near[:, 0]))
                areas.append(masks[:, [j, -1]].mean((2, 3)).cpu())
                imgs = [
                    [data[view, method][sl].cuda() for method in spec["endpoints"]]
                    for view in views
                ]
                partial.append(
                    split_values(clf, imgs, masks, y[sl].cuda(), j, width).cpu()
                )
            blocks = torch.cat(partial)
            surface = torch.cat(areas)
            np.savez_compressed(dest, values=blocks.numpy(), area=surface.numpy())
            credit = split_contributions(values, blocks.double(), j)
            torch.testing.assert_close(
                credit.sum(-1), parent[..., j], rtol=0, atol=1e-12
            )
            ci = bootstrap(
                (credit * 100).reshape(len(ids), -1).numpy(),
                angles["class"],
                angles.az // 30,
            ).reshape(4, 2, 2)
            for k, view in enumerate([*spec["views"], "all"]):
                for half, name in enumerate(["near", "far"]):
                    col = credit[:, k, half]
                    rows.append(
                        [
                            width,
                            region,
                            name,
                            view,
                            len(ids),
                            float(surface[:, half].mean() * 100),
                            float(col.sum()),
                            float(col.mean() * 100),
                            *ci[k, half],
                        ]
                    )
            print(width, region, round(time.monotonic() - start, 1), flush=True)
    table = pd.DataFrame(
        rows,
        columns=[
            "width",
            "region",
            "part",
            "view",
            "n",
            "area_percent",
            "equivalent_images",
            "delta_pp",
            "lo30",
            "hi30",
        ],
    )
    table.to_csv(out / "contributions.csv", index=False)
    print(table[table.view == "all"].round(3).to_string(index=False), flush=True)
    record(out / "protocol.json", config_info)
    files = sorted(out.glob("*.npz")) + [
        out / "contributions.csv",
        out / "protocol.json",
    ]
    (out / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
