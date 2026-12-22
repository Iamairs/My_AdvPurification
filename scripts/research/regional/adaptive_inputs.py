"""Read the previous cohort and supplementary fixed MSTAR observations."""

import numpy as np
import torch
from adaptive_protocol import read
from adaptive_screen import validation
from study import data

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier


def l2_observation(cache, key, steps, clf_info, x, y, ids):
    """L2 groups have no epsilon. Reuse the verified input identity and ordering."""
    path = cache.path / "resnet18" / key
    m = read(path / "manifest.json")
    image_path = path / "adv_images.npy"
    attack = m["attack"]
    if (
        m["checkpoint_sha256"] != clf_info["sha256"]
        or m["architecture"] != clf_info["architecture"]
        or m["model"] != "resnet18"
        or attack["name"] != key
        or attack["norm"].lower() != "l2"
        or attack["steps"] != steps
        or file_hash(image_path) != m["adv_sha256"]
    ):
        raise ValueError("Invalid L2 input group")
    array = np.load(image_path, allow_pickle=False, mmap_mode="r")
    if (
        list(array.shape) != m["shape"]
        or array.shape != tuple(x.shape)
        or array.dtype != np.float32
        or [cache.labels[sid] for sid in ids] != y.tolist()
    ):
        raise ValueError("Different L2 array or input identities")
    v = torch.from_numpy(array[[cache.indices[sid] for sid in ids]])
    d = (v - x).flatten(1)
    if (
        not v.isfinite().all()
        or v.min() < 0
        or v.max() > 1
        or abs(float(d.norm(dim=1).max()) - m["max_l2"]) > 2e-5
        or abs(float(d.abs().max()) - m["max_linf"]) > 2e-6
    ):
        raise ValueError("Invalid L2 pixels or disagreement with recorded maxima")
    cache.provenance["cases"][key] = {
        "attack": attack,
        "adv_sha256": m["adv_sha256"],
        "manifest_sha256": file_hash(path / "manifest.json"),
        "max_l2": m["max_l2"],
    }
    return v


def extended(cfg, clf_info, x, y, ids):
    ds = make_dataset(cfg, "test")
    low = []
    for item in cfg["attacks"]:
        alg = item["algorithm"]
        case = dict(
            item, name=f"{alg}4", epsilon=4 / 255, cache_group=f"resnet18/{alg}_4_255"
        )
        if alg == "pgd":
            case["step_size"] = 1 / 255
        low.append(case)
    extra = []
    for alg in ("fgsm", "bim"):
        for amount in (4, 8):
            spec = {
                "name": f"{alg}{amount}",
                "target": "classifier",
                "algorithm": alg,
                "norm": "linf",
                "epsilon": amount / 255,
                "cache_group": f"resnet18/{alg}_{amount}_255",
            }
            if alg == "bim":
                spec.update(steps=10, step_size=amount / 4 / 255)
            extra.append(spec)
    observations = {}
    provenance = []
    for path, cases in [
        (cfg["evaluation"]["standard_mstar_attack_run"], low),
        (cfg["comparison"]["second_run"], extra),
    ]:
        cache = MstarStandardAttackInputs(path, ds, cases, clf_info)
        for case in cases:
            key = case["name"]
            observations[key] = cache.batch(key, x, y, ids)
        if cases == extra:
            for key, steps in [("cw", 1000), ("deepfool", 50)]:
                observations[key] = l2_observation(
                    cache, key, steps, clf_info, x, y, ids
                )
        provenance.append(cache.provenance)
    return observations, provenance


def inputs(cfg, stage):
    if stage == "validation":
        classifiers, views, y, ids, meta = validation(cfg)
        views["half"] = torch.lerp(views["clean"], views["pgd10"], 0.5)
        return classifiers["target"], views, y, ids, meta
    if stage not in ("primary", "extended", "pilot"):
        raise ValueError("Unknown stage")
    clf, views, y, ids, meta = data(cfg, "test")
    old = resolve_path(cfg["regional"]["output"])
    ref = read(old / "confirm.json")
    if any(meta[k] != ref[k] for k in ("classifier", "cache", "data")):
        raise ValueError("Changed cohort resources")
    if stage == "extended":
        _, info = load_classifier(
            cfg["paths"]["base_classifier"],
            "cpu",
            expected_classes=meta["data"]["classes"],
        )
        views, extra = extended(cfg, info, views["clean"], y, ids)
        meta["supplementary"] = extra
    keep_ids = read(old / "ddim.json")["ids"] if stage == "pilot" else ref["ids"]
    lookup = {sid: i for i, sid in enumerate(ids)}
    keep = [lookup[sid] for sid in keep_ids]
    if len(set(keep)) != (200 if stage == "pilot" else 2225):
        raise ValueError("Unexpected cohort size")
    meta.update(ids=keep_ids, excluded=sorted(set(ids) - set(keep_ids)))
    return clf, {k: v[keep] for k, v in views.items()}, y[keep], keep_ids, meta
