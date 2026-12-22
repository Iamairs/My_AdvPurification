"""Exact replay of the frozen DDIM anchor for same-image paired postprocessing."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from spatial_fit import setup
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.research.regional.bundle import load_bundle


def anchor_dirs(cfg, stage):
    s, root = setup(cfg)
    settings, base = adaptive_setup(cfg)
    path = root / "anchors" / stage
    path.mkdir(parents=True, exist_ok=True)
    if stage == "validation":
        seeds = s["calibration_seeds"]
    elif stage == "repeat":
        seeds = s["holdout_seeds"]
    elif stage == "primary":
        seeds = settings["test_seeds"]
    else:
        raise ValueError("Unknown anchor split")
    return s, base, path, seeds


def manifest_path(root, seed):
    return root / f"anchor_{seed}.json"


def locked(cfg, stage):
    s, base, path, seeds = anchor_dirs(cfg, stage)
    lock = read(base / "floor" / "selection.json")
    source = base / ("validation" if stage == "repeat" else stage)
    original = read(source / "protocol.json")
    if s["anchor"] != "floor_uniform" or lock["floor"] != original["lock"]["minimum"]:
        raise ValueError("Changed anchor")
    for k in (
        "model",
        "grid",
        "eta",
        "gate",
        "classifier",
        "prior",
        "high",
        "model_hashes",
    ):
        if lock[k] != original["lock"][k]:
            raise ValueError("Different DDIM deployment")
    if stage == "repeat" and set(seeds) & set(original["seeds"]):
        raise ValueError("Noise overlap")
    if stage != "repeat" and seeds != original["seeds"]:
        raise ValueError("Unpaired noise")
    return s, base, path, seeds, source, original, lock


def reload_images(cfg, stage, seed, ids):
    s, _, root, seeds = anchor_dirs(cfg, stage)
    meta = read(manifest_path(root, seed))
    if (
        meta["ids"] != list(ids)
        or meta["seed"] != seed
        or seed not in seeds
        or meta["stage"] != stage
        or meta["anchor"] != s["anchor"]
    ):
        raise ValueError("Unexpected anchor metadata")
    result = {}
    for view, item in meta["files"].items():
        file = Path(item["path"])
        if file_hash(file) != item["sha256"]:
            raise ValueError("Invalid anchor array")
        array = np.load(file, mmap_mode="r", allow_pickle=False)
        if array.shape != (len(ids), 1, 128, 128) or array.dtype != np.float32:
            raise ValueError("Different input size")
        result[view] = torch.from_numpy(array.copy())
    return result, meta


def existing_image(source, seed, view, anchor):
    folder = source / f"images_{seed}"
    key = f"{view}_{anchor}.npy"
    if not (folder / "manifest.json").exists():
        return None
    m = read(folder / "manifest.json")
    if key not in m["images"]:
        return None
    if (
        m["protocol_sha256"] != file_hash(source / "protocol.json")
        or m["pred_sha256"] != file_hash(source / f"pred_{seed}.csv")
        or m["images"][key] != file_hash(folder / key)
    ):
        raise ValueError("Changed primary array or source table")
    return folder / key


def compare_existing(clf, tensors, clean, ids, obs):
    batch = 48
    for name, z in tensors.items():
        recorded = obs[obs.view == name].set_index("sample").loc[ids]
        vals = torch.cat([clf(block.cuda()).cpu() for block in z.split(batch)])
        correct = vals.argmax(1).numpy() == recorded.pred.to_numpy()
        mse = (z - clean).square().mean((1, 2, 3)).numpy()
        if not correct.all() or not np.allclose(
            mse, recorded.mse, rtol=2e-5, atol=1e-8
        ):
            raise ValueError(
                f"Anchor replay mismatch in {name} ({correct.sum()}/{len(ids)})"
            )
    return len(obs)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    cfg = config()
    stage = cfg.get("anchors", {}).get("stage", cfg["comparison"]["stage"])
    s, base, root, seeds, source, orig, lock = locked(cfg, stage)
    clf, views, _, ids, meta = inputs(cfg, "validation" if stage == "repeat" else stage)
    if (
        list(ids) != orig["ids"]
        or list(views) != orig["views"]
        or any(meta.get(k) != orig.get(k) for k in ("classifier", "data", "cache"))
    ):
        raise ValueError("Changed observations")
    bundle = base / "inference"
    policy = read(bundle / "policy.json")
    if (
        any(
            policy[k] != lock[k]
            for k in ("classifier", "prior", "grid", "gate", "high", "eta")
        )
        or policy["source_texture"] != lock["model_hashes"]["texture"]
    ):
        raise ValueError("Changed inference policy")
    model = load_bundle(
        bundle, device="cuda", layout="uniform", floor=lock["floor"], bf16=True
    )
    batch = orig["batch"]
    start = time.monotonic()
    requested = cfg.get("anchors", {}).get("collect_seeds", seeds)
    if not set(requested).issubset(seeds) or not requested:
        raise ValueError("Unknown noise seed")
    for seed in requested:
        manifest = manifest_path(root, seed)
        if manifest.is_file():
            reload_images(cfg, stage, seed, ids)
            print("verified", seed, flush=True)
            continue
        if stage != "repeat" and not (source / f"pred_{seed}.csv").exists():
            raise ValueError("Finish the corresponding baseline first")
        provenance = {
            "stage": stage,
            "seed": seed,
            "ids": list(ids),
            "lock": lock,
            "batch": batch,
            "anchor": s["anchor"],
            "source_protocol": file_hash(source / "protocol.json"),
            "policy_sha256": file_hash(bundle / "policy.json"),
            "files": {},
        }
        tensors = {}
        for name, tensor in views.items():
            found = existing_image(source, seed, name, s["anchor"])
            if found:
                destination = found
                z = torch.from_numpy(np.load(found, allow_pickle=False))
            else:
                destination = root / f"{name}_{seed}.npy"
                streams = noise_stream(seed)
                result = []
                for block in tensor.split(batch):
                    x = block.cuda()
                    z = model(x, noise(x, streams, lock["grid"]))
                    result.append(z.float().cpu())
                z = torch.cat(result)
                np.save(destination, z.numpy(), allow_pickle=False)
            if not z.isfinite().all() or z.min() < 0 or z.max() > 1:
                raise ValueError("Invalid output")
            provenance["files"][name] = {
                "path": str(destination),
                "sha256": file_hash(destination),
            }
            tensors[name] = z
            print(
                stage,
                seed,
                name,
                len(z),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if stage != "repeat":
            df = pd.read_csv(source / f"pred_{seed}.csv")
            obs = df[df.method == s["anchor"]]
            provenance["checked"] = compare_existing(
                clf, tensors, views["clean"], list(ids), obs
            )
            provenance["prediction_sha256"] = file_hash(source / f"pred_{seed}.csv")
        record(manifest, provenance)


if __name__ == "__main__":
    main()
