"""Recheck the 9-call variance shortlist using only old-source validation pairs."""

import numpy as np
import pandas as pd
import torch
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from adaptive_select import collect
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path


def setup(cfg):
    s = cfg["learned"]
    root = resolve_path(s["output"])
    root.mkdir(parents=True, exist_ok=True)
    return s, root


def candidates(cfg):
    s, _ = setup(cfg)
    a, base = adaptive_setup(cfg)
    meta = read(base / "variance.json")
    path = base / "variance_summary.csv"
    tab = pd.read_csv(path)
    if (
        meta["models"] != s["models"]
        or meta["config"]["adaptive"]["models"] != a["models"]
        or meta["classifier"] != cfg["classifier"]["sha256"]
        or meta["split"] != "val"
        or meta["config"]["refine"] != cfg["refine"]
        or len(meta["ids"]) != 120
        or file_hash(path) != s["screen"]
        or tab.duplicated(["model", "mode", "grid", "time"]).any()
        or not np.isfinite(tab.select_dtypes("number")).all().all()
    ):
        raise ValueError("Changed variance screen")
    learned = tab[tab["mode"] == "learned"].sort_values(
        ["score", "new_clean", "old_clean"], ascending=False
    )

    def spec(model, grid, high, variance="learned"):
        return {
            "model": model,
            "grid_name": grid,
            "grid": cfg["refine"]["grids"][grid],
            "eta": 1.0,
            "high": int(high),
            "variance": variance,
        }

    shortlist = []
    for model in s["models"]:
        best = learned[learned.model == model].iloc[0]
        shortlist.append(spec(model, best.grid, best.time))
    reference = spec("bridge", "quadratic", 150)
    if reference not in shortlist:
        shortlist.append(reference)
    return {
        "select": shortlist,
        "diagnostic": [spec("direct", "geometric", 120, "large")],
    }


def check(cfg, path, choices):
    s, _ = setup(cfg)
    meta = read(path / "select.json")
    lock = read(path / "selection.json")
    df = pd.read_csv(path / "select.csv")
    keys = ["sample", "view", "seed", "candidate", "gate"]
    expected = pd.MultiIndex.from_product(
        [
            meta["ids"],
            ["clean", "half", "pgd10"],
            s["seeds"]["validation"],
            range(len(choices)),
            ["fixed", "texture"],
        ],
        names=keys,
    )
    match = [c for c in choices if all(c[k] == lock[k] for k in c)]
    if (
        meta["config"] != cfg
        or meta["split"] != "val"
        or len(meta["ids"]) != 413
        or meta["candidates"] != choices
        or len(match) != 1
        or lock["gate"] != "texture"
        or lock["selection_sha256"] != file_hash(path / "select.csv")
        or len(df) != len(expected)
        or df.duplicated(keys).any()
        or len(expected.difference(df.set_index(keys).index))
        or not np.isfinite(df.select_dtypes("number")).all().all()
        or df.groupby("sample").label.nunique().max() != 1
        or not df.g.between(0, 1).all()
        or (df[df.gate == "fixed"].g != 1).any()
        or df.groupby(["sample", "view", "gate"]).g.std(ddof=0).max() > 1e-6
    ):
        raise ValueError("Incomplete validation replay")
    high = df.candidate.map(lambda i: choices[i]["high"])
    if (df.mean_T - (1 + df.g * (high - 1))).abs().max() > 1e-3:
        raise ValueError("Different restoration budget")
    return lock


def main():
    torch.set_num_threads(3)
    s, root = setup(cfg := config())
    for tag, choices in candidates(cfg).items():
        path = root / tag
        if not (path / "selection.json").exists():
            collect(cfg, choices, ["fixed", "texture"], path, s["seeds"]["validation"])
        lock = check(cfg, path, choices)
        if tag == "select":
            record(root / "selection.json", lock)
        files = sorted(path.glob("*.csv")) + sorted(path.glob("*.json"))
        (path / "SHA256SUMS").write_text(
            "".join(f"{file_hash(p)}  {p.name}\n" for p in files), encoding="utf8"
        )
        print(tag, lock["model"], lock["variance"], lock["high"], flush=True)


if __name__ == "__main__":
    main()
