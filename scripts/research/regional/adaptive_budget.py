"""Audit time allocation, endpoint edits and direction of changes per offline group."""

import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read, references
from adaptive_proximity import neighborhood
from adaptive_screen import setup
from evaluate import regions
from spatial_anchor import existing_image
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.bundle import load_bundle
from advpur.research.regional.policies import priorities, times


def arrays(root, spec):
    import numpy as np

    return {
        (view, method): torch.from_numpy(
            np.load(
                existing_image(root / "primary", spec["seed"], view, method),
                allow_pickle=False,
            )
        )
        for view in spec["views"]
        for method in spec["endpoints"]
    }


def region_masks(x, weights, names):
    proximity = neighborhood(weights, 16)
    masks = {}
    for k, m in zip(names, regions(x), strict=True):
        masks[(k, "near")] = m * proximity
        masks[(k, "far")] = m * (1 - proximity)
    scatter = (weights >= 0.1353352832366127).float()
    masks.update({("relax", "near"): scatter, ("relax", "far"): 1 - scatter})
    return masks


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    _, root = setup(cfg)
    dest = root / "attribution"
    spec = read(dest / "protocol.json")
    meta = read(root / "primary/protocol.json")
    lock = meta["lock"]
    model = load_bundle(
        root / "inference", device="cuda", layout="attention", floor=1, bf16=True
    )
    clf, views, _, ids, source = inputs(cfg, "primary")
    heat, digest = references(cfg, "test", ids)
    if (
        spec["ids"] != list(ids)
        or spec["reference"] != digest
        or spec["classifier"] != source["classifier"]
        or spec["source"] != file_hash(root / "primary/protocol.json")
    ):
        raise ValueError("Primary resources differ")
    outputs = arrays(root, spec)
    df = pd.read_csv(root / "primary" / f"pred_{spec['seed']}.csv")
    obs = df[df.method == "attention"].set_index(["view", "sample"])
    rows = []
    for i in range(0, len(ids), meta["batch"]):
        sl = slice(i, i + meta["batch"])
        ref = views["clean"][sl].cuda()
        masks = region_masks(ref, heat[sl].cuda(), spec["regions"])
        mask = torch.cat(list(masks.values()), 1).flatten(2)
        count = mask.sum(2)
        for view, xs in views.items():
            x = xs[sl].cuda()
            z1, z2 = [outputs[view, m][sl].cuda() for m in spec["endpoints"]]
            g = model.evidence(x)[0]["texture"]
            h = priorities(x, clf)["attention"]
            time0 = times(g, 0, lock["high"], lock["grid"][0])
            time1 = times(g, h, lock["high"], lock["grid"][0])
            check = obs.loc[view].loc[list(ids[sl])]
            torch.testing.assert_close(
                time1.mean((1, 2, 3)).cpu(),
                torch.tensor(check.mean_T.values, dtype=torch.float32),
                atol=0.0001,
                rtol=0,
            )
            torch.testing.assert_close(
                time1.std((1, 2, 3), correction=0).cpu(),
                torch.tensor(check.std_T.values, dtype=torch.float32),
                atol=0.0001,
                rtol=0,
            )
            columns = {
                "base": time0.expand_as(x),
                "attn": time1,
                "delta": time1 - time0,
                "increased": (time1 > time0).float(),
                "mse_base": (z1 - ref).square(),
                "mse_attn": (z2 - ref).square(),
                "difference": (z1 - z2).square(),
                "edit_base": (z1 - x).square(),
                "edit_attn": (z2 - x).square(),
                "pair_base": (z1 - outputs["clean", "uniform"][sl].cuda()).square(),
                "pair_attn": (z2 - outputs["clean", "attention"][sl].cuda()).square(),
            }
            summary = mask @ torch.cat(list(columns.values()), 1).flatten(2).transpose(
                1, 2
            )
            for sid, nums, area in zip(
                ids[sl], summary.tolist(), count.tolist(), strict=True
            ):
                for (region, part), vals, pixels in zip(masks, nums, area, strict=True):
                    rows.append([sid, view, region, part, pixels, *vals])
    result = pd.DataFrame(
        rows, columns=["sample", "view", "region", "part", "pixels", *columns]
    )
    if result.duplicated(["sample", "view", "region", "part"]).any():
        raise ValueError("Duplicated rows")
    result.to_csv(dest / "allocation_per_image.csv", index=False)
    for keys, suffix in [
        (["view", "region", "part"], "split"),
        (["view", "region"], "all"),
    ]:
        part = result if suffix == "split" else result[result.region != "relax"]
        table = part.drop(columns=["sample"]).groupby(keys).sum(numeric_only=True)
        table[list(columns)] = table[list(columns)].div(table.pixels, axis=0)
        table["area"] = table.pixels / (128 * 128 * len(ids))
        table.to_csv(dest / f"allocation_{suffix}.csv")
        print(
            table.loc["pgd"][
                [
                    "area",
                    "base",
                    "attn",
                    "delta",
                    "increased",
                    "mse_base",
                    "mse_attn",
                    "pair_base",
                    "pair_attn",
                ]
            ]
            .round(5)
            .to_string(),
            flush=True,
        )
    files = (
        sorted(dest.glob("*.csv"))
        + sorted(dest.glob("*.npz"))
        + [dest / "protocol.json"]
    )
    (dest / "SHA256SUMS").write_text(
        "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
