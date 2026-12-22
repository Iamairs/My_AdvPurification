"""Estimate the clean/paired time curves on the old validation split only."""

import csv
import time

import torch
from intervene import margins, prior
from study import data, record
from train import config, pairs

from advpur.common.config import merge, resolve_path
from advpur.common.models.classifier import load_classifier
from advpur.research.regional.adaptive import innovations, sample


def setup(cfg):
    cfg_ad = cfg["adaptive"]
    root = resolve_path(cfg_ad["output"])
    root.mkdir(parents=True, exist_ok=True)
    return cfg_ad, root


def get_prior(cfg, name):
    item = cfg["adaptive"]["models"][name]
    return prior(
        merge(
            cfg,
            {
                "diffusion": {"checkpoint": item["path"]},
                "regional": {"prior_sha256": item["sha256"]},
            },
        )
    )


def validation(cfg):
    clf, views, y, ids, meta = data(cfg, "val")
    ds = pairs(cfg, "val")
    source, info = load_classifier(
        cfg["adaptive"]["source_classifier"],
        "cuda",
        expected_classes=ds.original.classes,
    )
    if info["sha256"] != ds.manifest["recipe"]["attack_classifier"]["sha256"]:
        raise ValueError("Different validation source classifier")
    meta.update(
        source=info["sha256"],
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    return {"target": clf, "source": source.eval()}, views, y, ids, meta


def stats(z, x, ref, y, classifiers):
    if not z.isfinite().all():
        raise ValueError("Nonfinite output")
    cols = [
        y,
        (z - ref).square().mean((1, 2, 3)),
        (z - x).square().mean((1, 2, 3)).sqrt() * 255,
    ]
    for clf in classifiers.values():
        logits = clf(z)
        cols.extend((logits.argmax(1), margins(logits, y)))
    return torch.stack(cols, 1).tolist()


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = config()
    s, root = setup(cfg)
    classifiers, views, y, ids, meta = validation(cfg)
    grid = s["grid"]
    batch = s["batch"]
    record(root / "screen.json", meta)
    begin = time.monotonic()
    for name in s["models"]:
        pur = get_prior(cfg, name)
        rng = torch.Generator(device="cuda").manual_seed(s["screen_seed"])
        with (root / f"screen_{name}.csv").open(
            "w", encoding="utf8", newline=""
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "sample",
                    "view",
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
            for i in range(0, len(y), batch):
                sl = slice(i, i + batch)
                ref = views["clean"][sl].cuda()
                yy = y[sl].cuda()
                draws = innovations(ref, grid, rng)
                for view, tensor in views.items():
                    x = tensor[sl].cuda()
                    for eta in [0, 1]:
                        for t in grid:
                            if t:
                                with torch.autocast("cuda", dtype=torch.bfloat16):
                                    z = sample(
                                        pur,
                                        x,
                                        x.new_tensor(t),
                                        grid,
                                        draws,
                                        eta,
                                        start=t,
                                    )
                            else:
                                z = x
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
                    min(i + batch, len(y)),
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )


if __name__ == "__main__":
    main()
