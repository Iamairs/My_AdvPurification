"""Collect fixed-pair local margin labels offline; one independently checked batch at a time."""

import time

import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from spatial_fit import load_evidence
from study import record
from train import config, pairs

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint
from advpur.common.models.classifier import load_classifier
from advpur.research.regional.benefit import local_features, targets


def setup(cfg):
    s = cfg["benefit"]
    root = resolve_path(s["output"])
    root.mkdir(exist_ok=True, parents=True)
    return s, root


def original(cfg, stage):
    if stage == "primary":
        _, views, labels, ids, meta = inputs(cfg, "primary")
        meta.pop("config")
        meta.update(scope="offline fixed test inputs, no fitting")
        return views, labels, list(ids), meta
    if stage not in ("train", "val"):
        raise ValueError("Expected a named split")
    ds = pairs(cfg, stage)
    x, y, labels, ids = zip(*ds, strict=True)
    meta = {
        "data": dataset_fingerprint(ds.original),
        "pairs": cfg["regional"]["pairs_sha256"],
        "old": ds.manifest["recipe"]["attack_classifier"]["sha256"],
        "scope": "train only" if stage == "train" else "paired validation",
    }
    if len(ids) != len(set(ids)) or len(ids) != {"train": 2334, "val": 413}[stage]:
        raise ValueError("Unexpected pairs")
    return (
        {"clean": torch.stack(x), "pgd10": torch.stack(y)},
        torch.tensor(labels),
        list(ids),
        meta,
    )


def frozen(cfg, classes, which, device):
    path = (
        cfg["adaptive"]["source_classifier"]
        if which == "old"
        else cfg["paths"]["base_classifier"]
    )
    net, info = load_classifier(path, device, expected_classes=classes)
    if which == "target" and info["sha256"] != cfg["classifier"]["sha256"]:
        raise ValueError("Changed target classifier")
    net.eval().requires_grad_(False)
    if device == "cpu":
        net.to(memory_format=torch.channels_last)
    return net, info["sha256"]


@torch.no_grad()
def batch(models, observed, clean, labels, s):
    clf, evidence = models
    values = targets(
        clf, clean, observed, labels, s["grid"], s["seam"], s["blur"], s["tile_batch"]
    )
    stable, change, attention = local_features(
        clf, evidence, observed, s["grid"], s["transform"]
    )
    values.update(
        stable=stable,
        change=change,
        attention=attention,
        raw=clf(observed).argmax(1),
        truth=labels,
        changed=(observed != clean).flatten(1).any(1),
    )
    if not all(t.isfinite().all() for t in values.values()):
        raise ValueError("Invalid local measurements")
    return {k: v.detach().cpu().contiguous() for k, v in values.items()}


def load_parts(folder):
    meta = read(folder / "protocol.json")
    hashes = read(folder / "hashes.json")
    if hashes["protocol"] != file_hash(folder / "protocol.json"):
        raise ValueError("Changed benefit protocol")
    expected = [
        f"part_{i:04d}.pt"
        for i in range(0, len(meta["ids"]), meta["settings"]["batch"])
    ]
    if list(hashes["parts"]) != expected:
        raise ValueError("Missing local labels")
    chunks = []
    for name in expected:
        part = folder / name
        if hashes["parts"][name] != file_hash(part):
            raise ValueError("Changed margin observations")
        chunks.append(torch.load(part, weights_only=True, map_location="cpu"))
    data = {k: torch.cat([chunk[k] for chunk in chunks]) for k in chunks[0]}
    if not all(
        len(x) == len(meta["ids"]) and x.isfinite().all() for x in data.values()
    ):
        raise ValueError("Missing rows")
    return meta, data


@torch.inference_mode()
def collect(cfg, stage):
    s, root = setup(cfg)
    device = s["device"]
    torch.set_num_threads(s["threads"])
    if stage != "train":
        lock = read(root / "fit.json")
        if lock["weights"] != file_hash(root / "regression.pt"):
            raise ValueError("Refit changed")
        if stage == "primary" and not (root / "val/report/summary.csv").is_file():
            raise ValueError("Complete validation before transfer")
    views, y, ids, info = original(cfg, stage)
    if stage != "train" and set(ids) & set(lock["ids"]):
        raise ValueError("Training overlap")
    names = s["source"] if stage != "primary" else ["target"]
    evidence, digest = load_evidence(cfg, device=device)
    nets = {}
    for which in names:
        net, checksum = frozen(cfg, info["data"]["classes"], which, device)
        if which == "old" and checksum != info["old"]:
            raise ValueError("Wrong classifier for old-source pair")
        nets[which] = net, checksum
    begin = time.monotonic()
    for view, observation in views.items():
        if view == "clean":
            continue
        folders = {}
        for which, (_, checksum) in nets.items():
            folder = root / stage / f"{which}_{view}"
            folder.mkdir(exist_ok=True, parents=True)
            meta = {
                "ids": ids,
                "stage": stage,
                "source": info,
                "classifier": checksum,
                "evidence": digest,
                "view": view,
                "name": which,
                "torch": str(torch.__version__),
                "settings": dict(s, stage=stage),
            }
            path = folder / "protocol.json"
            if path.exists() and meta != read(path):
                raise ValueError("Existing batch protocol differs")
            record(path, meta)
            hpath = folder / "hashes.json"
            hashes = (
                read(hpath)
                if hpath.is_file()
                else {"protocol": file_hash(path), "parts": {}}
            )
            if hashes["protocol"] != file_hash(path):
                raise ValueError("Changed protocol")
            folders[which] = folder, hashes
        for i in range(0, len(y), s["batch"]):
            sl = slice(i, i + s["batch"])
            observed = observation[sl].to(device)
            clean = views["clean"][sl].to(device)
            if device == "cpu":
                observed = observed.contiguous(memory_format=torch.channels_last)
                clean = clean.contiguous(memory_format=torch.channels_last)
            labels = y[sl].to(device)
            for which, (net, _) in nets.items():
                folder, hashes = folders[which]
                file = folder / f"part_{i:04d}.pt"
                if file.name in hashes["parts"]:
                    if hashes["parts"][file.name] != file_hash(file):
                        raise ValueError("Changed stored block")
                    continue
                block = batch((net, evidence), observed, clean, labels, s)
                temp = file.with_suffix(".pending")
                torch.save(block, temp)
                temp.replace(file)
                hashes["parts"][file.name] = file_hash(file)
                temp = folder / "hashes.tmp"
                record(temp, hashes)
                temp.replace(folder / "hashes.json")
                print(
                    stage,
                    view,
                    which,
                    min(i + s["batch"], len(y)),
                    round(time.monotonic() - begin, 2),
                    flush=True,
                )
        for folder, _ in folders.values():
            load_parts(folder)


if __name__ == "__main__":
    cfg = config()
    collect(cfg, cfg["benefit"]["stage"])
