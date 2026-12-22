"""Compare locked mean-time and spatial policies with externally coupled noise."""

import csv
import time

import numpy as np
import torch
import torch.nn.functional as F
from adaptive_inputs import inputs
from adaptive_protocol import evidence, read, references
from adaptive_screen import get_prior, setup
from adaptive_select import noise, noise_stream
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.data import make_dataset
from advpur.research.regional.adaptive import sample
from advpur.research.regional.policies import priorities, times
from advpur.research.sar_structure.response import contrast_kernel


def measures(z, x, ref, heat, t, g):
    """Reference-dependent offline quantities, called only after obtaining predictions."""
    kernel = contrast_kernel(z)
    a, b = F.conv2d(z, kernel), F.conv2d(ref, kernel)
    weight = heat[..., 2:-2, 2:-2]
    dims = (1, 2, 3)
    similarity = (weight * a * b).sum(dims) / (
        (weight * a.square()).sum(dims) * (weight * b.square()).sum(dims)
    ).sqrt().clamp_min(1e-12)
    return {
        "mean_T": t.mean(dims),
        "std_T": t.std(dims, correction=0),
        "gate": g.flatten(),
        "mse": (z - ref).square().mean(dims),
        "edit": 255 * (z - x).square().mean(dims).sqrt(),
        "asc_cos": similarity,
        "asc_mse": (weight * (a - b).square()).sum(dims)
        / weight.sum(dims).clamp_min(1e-12),
    }


def allocation(key, lock, gates, fields):
    low = lock["minimum"] if key.startswith("floor_") else 1
    key = key.removeprefix("floor_")
    gate = "fixed" if key in ("fixed", "fixed_attention") else lock["gate"]
    layout = {"fixed": "uniform", "fixed_attention": "attention"}.get(key, key)
    g = gates[gate]
    t = times(g, fields[layout], lock["high"], lock["grid"][0], floor=low)
    return t, g


def protocol(cfg, stage):
    s, root = setup(cfg)
    lock = read(root / "selection.json")
    if file_hash(root / "select.csv") != lock["selection_sha256"]:
        raise ValueError("Changed selection observations")
    clf, views, y, ids, meta = inputs(cfg, stage)
    pur = get_prior(cfg, lock["model"])
    bank, hashes = evidence(cfg)
    if (
        lock["model_hashes"] != hashes
        or lock["prior"] != s["models"][lock["model"]]["sha256"]
        or meta["classifier"] != lock["classifier"]
    ):
        raise ValueError("Changed deployment resources")
    heat, reference_digest = references(cfg, meta["split"], ids)
    methods = list(cfg["comparison"]["extended" if stage == "extended" else "primary"])
    if cfg.get("floor_study", {}).get("compare", False):
        extra = read(root / "floor" / "selection.json")
        if file_hash(root / "floor" / "select.csv") != extra["selection_sha256"] or any(
            lock[k] != extra[k]
            for k in (
                "model",
                "model_hashes",
                "gate",
                "grid",
                "eta",
                "high",
                "classifier",
                "prior",
            )
        ):
            raise ValueError("Floor search changed unrelated settings")
        lock.update(minimum=extra["floor"], floor_sha256=extra["selection_sha256"])
        if lock["minimum"] != 1:
            methods += ["floor_uniform", "floor_attention"]
    seeds = (
        s["validation_seeds"]
        if stage == "validation"
        else s["test_seeds"][:1]
        if stage in ("extended", "pilot")
        else s["test_seeds"]
    )
    meta.update(
        stage=stage,
        ids=list(ids),
        seeds=seeds,
        methods=methods,
        views=list(views),
        lock=lock,
        labels_sha256=reference_digest,
        batch=s["batch"],
        nfe=len(lock["grid"]) - 1,
        scope="MSTAR fixed classifier transfer",
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        autocast="bfloat16 DDIM only",
    )
    return clf, views, y, ids, meta, pur, bank, heat


def store_example(examples, sid, slot, x, view, key, z, t):
    if view not in ("clean", "pgd", "autoattack"):
        return
    first = examples.setdefault(sid, {})
    bucket = first.setdefault(view, {"input": x[slot].cpu()})
    bucket[key] = {"image": z[slot].cpu(), "time": t[slot].cpu()}


@torch.no_grad()
def run(cfg, stage):
    s, root = setup(cfg)
    clf, views, y, ids, meta, pur, bank, heat = protocol(cfg, stage)
    if "clean" in views:
        reference_images = views["clean"]
    else:
        ds = make_dataset(cfg, "test")
        by_id = {r["output"]: i for i, r in enumerate(ds.records)}
        reference_images = torch.stack([ds[by_id[sid]][0] for sid in ids])
    lock = meta["lock"]
    grid = lock["grid"]
    batch = s["batch"]
    root = root / stage
    root.mkdir(exist_ok=True)
    if (root / "protocol.json").exists() and read(root / "protocol.json") != meta:
        raise ValueError("Different protocol at output directory, choose a new path")
    record(root / "protocol.json", meta)
    start = time.monotonic()
    for seed in meta["seeds"]:
        streams = noise_stream(seed)
        final = root / f"pred_{seed}.csv"
        if final.is_file():
            print("Existing seed", seed, flush=True)
            continue
        examples = {}
        # Optional offline diagnostics. Keep full-precision predictions only
        # for the first draw, indexed in exactly the same order as protocol.json.
        save_images = cfg["comparison"].get("save_images", [])
        if set(save_images) - set(meta["methods"]):
            raise ValueError("Unknown method requested for diagnostic images")
        saved = {}
        if seed == meta["seeds"][0] and save_images:
            images = root / f"images_{seed}"
            images.mkdir(exist_ok=True)
            for view in views:
                for method in save_images:
                    saved[view, method] = np.lib.format.open_memmap(
                        images / f"{view}_{method}.npy",
                        mode="w+",
                        shape=tuple(reference_images.shape),
                        dtype=np.float32,
                    )
        partial = final.with_suffix(".pending")
        with partial.open("w", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream)
            columns = [
                "seed",
                "sample",
                "view",
                "method",
                "label",
                "pred",
                "correct",
                "raw_pred",
                "mean_T",
                "std_T",
                "gate",
                "mse",
                "edit",
                "asc_cos",
                "asc_mse",
            ]
            writer.writerow(columns + [f"logit_{j}" for j in range(10)])
            for i in range(0, len(y), batch):
                sl = slice(i, i + batch)
                draws = noise(next(iter(views.values()))[sl].cuda(), streams, grid)
                yy = y[sl].cuda()
                weights = heat[sl].cuda()
                ref = reference_images[sl].cuda()
                for view, tensor in views.items():
                    x = tensor[sl].cuda()
                    gates, local = bank(x)
                    fields = priorities(x, clf, local)
                    raw = clf(x).argmax(1)
                    for key in meta["methods"]:
                        t, g = allocation(key, lock, gates, fields)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            z = sample(pur, x, t, grid, draws, lock["eta"])
                        logits = clf(z)
                        pred = logits.argmax(1)
                        m = measures(z, x, ref, weights, t, g)
                        numbers = torch.cat(
                            [
                                torch.stack(
                                    [yy, pred, pred == yy, raw, *m.values()], 1
                                ),
                                logits,
                            ],
                            1,
                        )
                        if not numbers.isfinite().all():
                            raise ValueError("Invalid output")
                        if (view, key) in saved:
                            saved[view, key][sl] = z.float().cpu().numpy()
                        for j, (sid, row) in enumerate(zip(ids[sl], numbers.tolist())):
                            writer.writerow(
                                [seed, sid, view, key, *map(int, row[:4]), *row[4:]]
                            )
                            if seed == meta["seeds"][0] and (i + j) % 97 == 0:
                                store_example(examples, sid, j, x, view, key, z, t)
                stream.flush()
                print(
                    stage,
                    seed,
                    min(i + batch, len(y)),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        if examples:
            torch.save(examples, root / f"examples_{seed}.pt")
        if saved:
            for array in saved.values():
                array.flush()
            record(
                images / "manifest.json",
                {
                    "protocol_sha256": file_hash(root / "protocol.json"),
                    "pred_sha256": file_hash(partial),
                    "images": {
                        f"{view}_{method}.npy": file_hash(
                            images / f"{view}_{method}.npy"
                        )
                        for view, method in saved
                    },
                },
            )
        partial.replace(final)
        print("Completed", final, file_hash(final), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    cfg = config()
    run(cfg, cfg["comparison"]["stage"])
