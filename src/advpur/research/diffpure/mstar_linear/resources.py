"""Bounded, replayable resources for the linear-amplitude retraining study."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from ....common.artifacts import atomic_json, file_hash, json_hash
from ....common.attacks import pgd
from ....common.config import load_config
from ....common.data import dataset_fingerprint, make_dataset
from ....common.models.classifier import load_classifier

CONFIG = "configs/research/diffpure/mstar_linear/retrain.yaml"
MANIFEST = "034cf965aac1d4fc45b21fc4c1e77961ba59d47664b94a53298a36fc6fc07e7e"
READER = "75ded973368d3042dab08e7bd4ac5d0d68e37cdfd6624d24ac0b136a7f58d894"
VERSION = "mstar_soc_linear_v1_20261214"
COUNTS = {"train": 2334, "val": 413}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_tensor(path: Path, payload):
    """One atomic slot. A machine restart cannot replace the previous file halfway."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return file_hash(path)


def configuration(smoke=False):
    cfg = load_config(CONFIG)
    if (cfg["resources"]["manifest_sha256"] != MANIFEST or cfg["classifier"]["sha256"] != READER
            or cfg["dataset"]["version"] != VERSION or cfg["classifier"]["name"] != "resnet18"):
        raise ValueError("Expected the matching linear MSTAR and ResNet-18 release")
    plan = cfg["linear_retraining"]
    if plan["validation"]["split"] != "val":
        raise ValueError("Retraining only permits train and validation data")
    if smoke:
        cfg["profile"] = "smoke"
        cfg["limits"].update(train=8, val=2)
        cfg["diffusion"]["model"].update(model_channels=32, num_res_blocks=1, channel_mult=[1, 1, 1, 1],
                                           attention_resolutions=[])
        for key in ("shared", "paired_sde", "direct75"):
            plan[key].update(steps=2, save_every=1, log_every=1)
        plan["shared"]["batch"] = 4
        plan["direct75"]["batch"] = 4
        plan["readout"].update(epochs=2, batch=4, feature_batch=2)
        plan["validation"]["batch"] = 2
    return cfg


@dataclass
class Chips:
    clean: torch.Tensor
    labels: torch.Tensor
    ids: list[str]
    fingerprint: dict
    observed: torch.Tensor | None = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        if self.observed is None:
            raise ValueError("No registered observations")
        return self.clean[index], self.observed[index], self.labels[index], self.ids[index]


def read_chips(cfg):
    data = {}
    for split, count in COUNTS.items():
        ds = make_dataset(cfg, split)
        fp = dataset_fingerprint(ds)
        if (fp["manifest_sha256"] != MANIFEST or fp["gray_representation"] != "linear_amplitude"
                or fp["full_count"] != count or fp["dataset_version"] != VERSION
                or (cfg["profile"] != "smoke" and len(ds) != count)):
            raise ValueError(f"Unexpected {split} resources")
        images, labels, ids = zip(*(ds[i] for i in range(len(ds))))
        if json_hash(ids) != fp["sample_ids_sha256"] or any(not i.startswith(split+"/") for i in ids):
            raise ValueError("Unexpected sample order or split")
        data[split] = Chips(torch.stack(images), torch.tensor(labels), list(ids), fp)
    if set(data["train"].ids) & set(data["val"].ids):
        raise ValueError("Train/validation overlap")
    return data


def frozen_reader(cfg, data, device, overlay=None):
    settings = load_config(CONFIG, overlays=[overlay])["classifier"] if overlay else cfg["classifier"]
    fp = data["train"].fingerprint
    reader, info = load_classifier(settings["checkpoint"], device, fp["classes"], expected_data=fp, settings=settings)
    if (info["sha256"] != settings["sha256"] or info["dataset_manifest_sha256"] != MANIFEST
            or reader.training or any(p.requires_grad for p in reader.parameters())):
        raise ValueError("Unexpected classifier identity or mode")
    return reader, info


def check_pairs(data, recipe, payload):
    if (payload.get("recipe") != recipe or set(payload["inputs"]) != set(COUNTS)
            or set(data) != set(COUNTS)):
        raise ValueError("Paired inputs belong to a different training recipe")
    for split, chips in data.items():
        record = payload["inputs"][split]
        x = record["values"]
        if (record["ids"] != chips.ids or record["digest"] != tensor_digest([x])
                or x.shape != chips.clean.shape or x.dtype != torch.float32
                or not x.isfinite().all() or x.min() < 0 or x.max() > 1
                or (x-chips.clean).abs().max() > recipe["attack"]["epsilon"] + 2e-6):
            raise ValueError(f"Invalid {split} pairing, integrity or L-infinity budget")
        chips.observed = x


def pairs(cfg, data, reader, info, device, folder):
    """Keep just one FP32 tensor per split, without a copy of the source PNGs."""
    plan = cfg["linear_retraining"]
    attack, batch = plan["attack"], plan["pair_batch"]
    if (info["sha256"] != READER or info["dataset_manifest_sha256"] != MANIFEST
            or set(data) != set(COUNTS)
            or attack["norm"] != "linf" or attack["target"] != "classifier"
            or attack["steps"] != 10 or not math.isclose(attack["epsilon"], 8/255)
            or not math.isclose(attack["step_size"], 2/255) or not attack["random_start"]
            or attack["loss"] != "ce" or attack["restarts"] != 1 or attack["eot"] != 1):
        raise ValueError("Unexpected reader or pairing recipe")
    recipe = dict(profile=cfg["profile"], manifest=MANIFEST, classifier=READER, attack=attack,
                  batch=batch, seed=plan["pair_seed"], code=file_hash(pgd.__file__),
                  splits={k: v.fingerprint for k, v in data.items()})
    path = folder/"pairs.pt"
    index = folder/"manifest.json"
    if path.exists():
        if index.exists() and read_json(index)["sha256"] != file_hash(path):
            raise ValueError("Paired tensor archive has changed")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        check_pairs(data, recipe, payload)
    else:
        if index.exists():
            raise FileNotFoundError("Pair metadata exists without its corresponding tensor archive")
        torch.manual_seed(recipe["seed"])
        payload = dict(recipe=recipe, inputs={})
        for split, chips in data.items():
            outputs = []
            for x, y in zip(chips.clean.split(batch), chips.labels.split(batch), strict=True):
                outputs.append(pgd.pgd_eot(reader, x.to(device), y.to(device), attack).cpu())
            values = torch.cat(outputs)
            payload["inputs"][split] = dict(ids=chips.ids, values=values, digest=tensor_digest([values]))
        check_pairs(data, recipe, payload)
        save_tensor(path, payload)
    summary = {}
    with torch.no_grad():
        for split, chips in data.items():
            def correct(x):
                logits = torch.cat([reader(part.to(device)).cpu() for part in x.split(batch)])
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite classifier scores")
                return int((logits.argmax(1) == chips.labels).sum())
            summary[split] = dict(count=len(chips), clean=correct(chips.clean), pgd10=correct(chips.observed),
                                  linf_max=float((chips.clean-chips.observed).abs().max()),
                                  digest=payload["inputs"][split]["digest"])
    result = dict(recipe=recipe, sha256=file_hash(path), summary=summary)
    atomic_json(index, result)
    print("pairs", summary, flush=True)
    return result
