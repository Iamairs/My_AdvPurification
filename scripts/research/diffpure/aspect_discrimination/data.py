"""Strict cache readers shared by the analysis and training scripts."""
import csv
import os
from pathlib import Path
import time

import torch

from paths import BASE, DOC, OUT, file_hash, json_hash, read, atomic_json
from fit_transport_full import batches


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save(path, data, identity):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(data, tmp)
    tmp.replace(path)
    atomic_json(path.with_suffix(".json"), dict(sha256=file_hash(path), identity=identity))


def valid(path, identity):
    meta = path.with_suffix(".json")
    return path.exists() and meta.exists() and read(meta) == dict(sha256=file_hash(path), identity=identity)


def load(path, identity):
    if not valid(path, identity):
        raise ValueError(f"Missing or incompatible {path}")
    return torch.load(path, weights_only=True, map_location="cpu")


def combine(items):
    arrays, ids = {}, []
    for item in items:
        ids.extend(item["ids"])
        for key, v in item.items():
            if key != "ids":
                arrays.setdefault(key, []).append(v)
    merged = {k: torch.cat(v) for k,v in arrays.items()}
    if len(set(ids)) != len(ids) or not all(len(v)==len(ids) for v in merged.values()):
        raise ValueError("Inconsistent or duplicate samples")
    return dict(ids=ids, **merged)


def dev_data(spec, split):
    folder = OUT / "cache" / split
    protocol = read(folder / "protocol.json")
    meta = read(folder / "complete.json")
    if protocol["source"] != json_hash(spec) or meta["protocol"] != json_hash(protocol):
        raise ValueError("Unverified DDIM endpoints")
    bs = protocol["batch"]
    pack = combine(load(folder/f"{j:04d}.pt", [meta["protocol"], j])
                   for j in range(0,len(protocol["ids"]),bs))
    if pack["ids"] != protocol["ids"]:
        raise ValueError("Different sample order")
    return pack


def evaluation(spec, stage="test"):
    def unpack(batch):
        views = batch["views"]
        return dict(ids=batch["ids"], y=batch["labels"], raw=views["clean"]["x"],
                    clean=views["clean"]["z"], pgd=views["pgd"]["z"], aa=views["autoattack"]["z"],
                    raw_pgd=views["pgd"]["x"], raw_aa=views["autoattack"]["x"])
    if stage not in ("test", "repeat") or read(BASE / "collected.json")["protocol"] != json_hash(spec):
        raise ValueError("Unexpected fixed evaluation")
    return combine(unpack(b) for b in batches(BASE, spec, stage))


def extension(spec, stage="transfer"):
    folder = BASE / stage
    protocol = read(folder/"protocol.json")
    if protocol["source"] != json_hash(spec) or read(BASE/f"{stage}.json")["protocol"] != json_hash(protocol):
        raise ValueError("Changed extension protocol")
    parts = []
    for j in range(0, len(protocol["ids"]), 10):
        path = folder/f"{j:04d}.pt"
        if read(path.with_suffix(".json")) != [json_hash(protocol), file_hash(path)]:
            raise ValueError(f"Extension hash mismatch: {path}")
        b = torch.load(path, map_location="cpu", weights_only=True)
        parts.append(dict(ids=b["ids"], y=b["labels"], **{k:v["z"] for k,v in b["views"].items()}))
    result = combine(parts)
    if result["ids"] != protocol["ids"]:
        raise ValueError("Extension sample order changed")
    return result


def since(start):
    return round(time.monotonic()-start, 2)


def gpu_memory(device):
    return round(torch.cuda.max_memory_reserved(device)/2**20, 1)
