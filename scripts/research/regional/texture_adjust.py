"""Compare texture gains on cached anchors without running the diffusion model again."""

import itertools

import pandas as pd
import torch
from adaptive_protocol import read
from postprocess import inputs_and_context, write_predictions
from spatial_fit import fit_dir
from spatial_protect import report as structured_report
from spatial_protect import score, validate
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.texture import TextureAdjustment


def candidates(spec):
    options = {"anchor": {"rule": {}}}
    for k, scale in itertools.product([0, *spec["filters"]], spec["scales"]):
        options[f"scale_{k}_{scale}"] = {
            "rule": {"mode": "scale", "highpass": k, "strength": scale}
        }
    for k, w, e in itertools.product(
        spec["filters"], [0, *spec["widths"]], spec["energies"]
    ):
        options[f"match_{k}_{w}_{e}"] = {
            "rule": {"mode": "match", "highpass": k, "width": w, "strength": e}
        }
    return options


def choose(df, meta, path):
    table = score(df, "validation")
    table.groupby(["method", "seed"]).mean().to_csv(path / "seeds.csv")
    result = (
        table.groupby("method")
        .mean()
        .sort_values(["score", "new_pgd10", "new_clean"], ascending=False)
    )
    result.to_csv(path / "accuracy.csv")
    base = result.loc["anchor"]
    eligible = result[
        (result.new_clean >= base.new_clean - 0.005)
        & (result.new_pgd10 >= base.new_pgd10 - 0.005)
    ]
    best = eligible.index[0]
    lock = {
        "name": best,
        "settings": meta["methods"][best],
        "anchor": meta["lock"],
        "source": meta["source_classifier"],
        "net": meta["net"],
        "pred": file_hash(path / "pred.csv"),
    }
    record(path / "selection.json", lock)
    print(
        result.loc[
            ["anchor", *result.index[:6]],
            [
                "score",
                "new_clean",
                "new_pgd10",
                "old_clean",
                "old_pgd10",
                "asc_cos_pgd10",
            ],
        ]
        .round(4)
        .to_string()
    )
    print("frozen", best, flush=True)


def controls(pick, protect):
    rule = pick["settings"]["rule"]
    return {
        "anchor": {"rule": {}},
        "anchor_protected": {"rule": {}, "protect": protect},
        "tuned_protected": {"rule": rule, "protect": protect},
        **{
            layout: {"rule": rule, "layout": layout}
            for layout in ["uniform", "protect", "emphasize", "shift", "local", "joint"]
        },
    }


class Adjustment(TextureAdjustment):
    def apply(self, **kwargs):
        out = super().apply(**kwargs)
        return out, torch.zeros_like(out)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    spec = cfg["gain_recovery"]
    stage = spec["stage"]
    base, meta, clf, old, views, y, heat, net = inputs_and_context(cfg, stage)
    root = resolve_path(spec["output"])
    sub = root / stage
    sub.mkdir(parents=True, exist_ok=True)
    methods = candidates(spec)
    if stage != "validation":
        path = root / "validation"
        lock = read(path / "selection.json")
        if (
            lock["pred"] != file_hash(path / "pred.csv")
            or lock["net"] != meta["net"]
            or lock["anchor"] != meta["lock"]
            or lock["settings"] != methods[lock["name"]]
        ):
            raise ValueError("Different validation protocol")
        _, spatial = fit_dir(cfg)
        protection = read(spatial / "protection/validation/selection.json")
        protect = protection["methods"][protection["chosen"]["paired"]]
        methods = controls(lock, protect)
        meta.update(
            chosen={"gain": "uniform", "protected": "tuned_protected"}, selection=lock
        )
    meta.update(methods=methods)
    write_predictions(cfg, sub, meta, clf, old, views, y, heat, net, Adjustment)
    df = pd.read_csv(sub / "pred.csv")
    validate(df, meta)
    if stage == "validation":
        choose(df, meta, sub)
    else:
        structured_report(df, meta, sub, base)


if __name__ == "__main__":
    main()
