"""Compare 9-call DDIM grids on a stratified subset of validation IDs."""

import csv
import random
import time

import pandas as pd
import torch
from adaptive_screen import get_prior, setup, stats, validation
from study import record
from train import config

from advpur.research.regional.adaptive import innovations, sample


def indices(y, count, seed):
    rng = random.Random(seed)
    per_class = [
        rng.sample((y == c).nonzero().flatten().tolist(), count) for c in y.unique()
    ]
    return [ix for group in zip(*per_class) for ix in group]


def summary(root):
    df = pd.read_csv(root / "refine.csv")
    df["new_ok"] = df.target == df.label
    df["old_ok"] = df.source == df.label
    table = (
        df.groupby(["model", "grid", "eta", "time", "view"])[
            ["old_ok", "new_ok", "edit"]
        ]
        .mean()
        .unstack("view")
    )
    table.columns = ["_".join(k) for k in table.columns]
    table["screen"] = 0.5 * table.old_ok_pgd10 + 0.5 * table.new_ok_pgd10
    table = table.sort_values(
        ["screen", "new_ok_clean", "old_ok_clean"], ascending=False
    )
    table.to_csv(root / "refine_summary.csv")
    print(table.groupby("model").head(4).round(3).to_string(), flush=True)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = config()
    s, root = setup(cfg)
    f = cfg["refine"]
    classifiers, views, y, ids, meta = validation(cfg)
    use = indices(y, f["per_class"], f["seed"])
    ids = [ids[i] for i in use]
    meta.update(ids=ids, per_class=f["per_class"], seed=f["seed"])
    record(root / "refine.json", meta)
    views = {k: v[use] for k, v in views.items()}
    y = y[use]
    begin = time.monotonic()
    with (root / "refine.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sample",
                "view",
                "model",
                "grid",
                "eta",
                "time",
                "label",
                "mse",
                "edit",
                "target",
                "margin",
                "source",
                "source_margin",
            ]
        )
        for name in s["models"]:
            pur = get_prior(cfg, name)
            rng = torch.Generator(device="cuda").manual_seed(f["seed"])
            for i in range(0, len(y), s["batch"]):
                sl = slice(i, i + s["batch"])
                yy = y[sl].cuda()
                ref = views["clean"][sl].cuda()
                draws = innovations(ref, s["grid"], rng)
                for grid_name, grid in f["grids"].items():
                    for view, tensor in views.items():
                        x = tensor[sl].cuda()
                        for eta in f["etas"]:
                            for t in f["times"]:
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    z = sample(
                                        pur,
                                        x,
                                        x.new_tensor(t),
                                        grid,
                                        draws,
                                        eta,
                                        start=t if t in grid else None,
                                    )
                                rows = stats(z, x, ref, yy, classifiers)
                                for sid, (
                                    target,
                                    mse,
                                    edit,
                                    new,
                                    margin,
                                    old,
                                    legacy,
                                ) in zip(ids[sl], rows):
                                    writer.writerow(
                                        [
                                            sid,
                                            view,
                                            name,
                                            grid_name,
                                            eta,
                                            t,
                                            int(target),
                                            mse,
                                            edit,
                                            int(new),
                                            margin,
                                            int(old),
                                            legacy,
                                        ]
                                    )
                    stream.flush()
                    print(
                        name,
                        i,
                        grid_name,
                        round(time.monotonic() - begin, 1),
                        flush=True,
                    )
    summary(root)


if __name__ == "__main__":
    main()
