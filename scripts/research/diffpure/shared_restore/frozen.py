"""Protocol-checked image archives. Generation and benchmark reader evaluation are separate steps."""
import hashlib
from pathlib import Path
import torch

import study as s
import panels
import collect_shared as collect
import extended

ROOT = s.ROOT/"images"
DEST = s.DOC/"images"


def initialize(group, spec, methods, routes, model, code, device):
    if (not set(routes).issubset(panels.VIEWS) or len(set(routes)) != len(routes) or not methods
            or len(set(methods)) != len(methods) or Path(group).name != group or group.startswith(".")):
        raise ValueError("Invalid group of paired outputs")
    data = panels.pack()
    current = collect.metadata("test")
    extra = extended.config(current)
    if (s.read(extended.DEST/"complete.json")["protocol"] != s.json_hash(extra)
            or s.read(s.DOC/"shared_test_complete.json")["protocol"] != s.json_hash(current)
            or current["ids"] != s.json_hash(data["ids"]) or current["labels"] != s.json_hash(data["y"].tolist())):
        raise ValueError("Unmatched test images")
    ids = data["ids"]
    generator = torch.Generator(device=device).manual_seed(current["noise_seed"])
    noise = torch.cat([torch.randn(batch.shape, generator=generator, device=device).cpu()
                       for batch in data["views"]["clean"].split(s.BS)])
    if (s.ct.fingerprint([noise]) != current["noise"] or current["parent"] != s.json_hash(spec)
            or len(ids) != 2425):
        raise ValueError("Changed inputs or noise")
    settings = dict(group=group, model=model, shared=s.json_hash(current), extended=s.json_hash(extra),
                    batch=s.BS, n=len(ids), methods=list(methods), routes=list(routes),
                    ids=current["ids"], field=current["noise"], panel=s.json_hash(s.read(panels.DEST/"protocol.json")),
                    script=s.sha(__file__), code=code)
    s.paths.write_once(DEST/group/"protocol.json", settings)
    return settings, data, noise


def file(meta, route, j):
    if route not in meta["routes"] or not 0 <= j < meta["n"] or j % meta["batch"]:
        raise ValueError("Invalid group of images")
    return ROOT/meta["group"]/route/f"{j:04d}.pt", [s.json_hash(meta), route, j]


def batch(meta, route, j):
    path, key = file(meta, route, j)
    out = s.load(path, key)
    if list(out["pixels"]) != meta["methods"] or len(out["ids"]) != min(meta["n"]-j, meta["batch"]):
        raise ValueError("Different image groups")
    return out


def save(meta, route, j, ids, images, extra=None):
    if list(images) != meta["methods"] or len(set(ids)) != len(ids):
        raise ValueError("Unexpected methods or image order")
    for name, image in images.items():
        if (image.shape != (len(ids), 1, 128, 128) or image.dtype != torch.float32
                or not torch.isfinite(image).all() or image.min() < 0 or image.max() > 1):
            raise ValueError(f"Incorrect image in {name}")
    path, key = file(meta, route, j)
    pixels = {k: v.detach().cpu().contiguous().clone() for k, v in images.items()}
    s.save(path, dict(ids=ids, pixels=pixels, extra=extra or {}), key)


def digest(meta):
    files = hashlib.sha256()
    for rt in meta["routes"]:
        for j in range(0, meta["n"], meta["batch"]):
            path, key = file(meta, rt, j)
            identity = s.read(path.with_suffix(".json"))
            if not path.is_file() or identity["identity"] != key:
                raise ValueError("Incomplete image archive")
            files.update(bytes.fromhex(identity["sha256"]))
    return files.hexdigest()


def finish(meta, data):
    for rt in meta["routes"]:
        for j in range(0, meta["n"], meta["batch"]):
            if batch(meta, rt, j)["ids"] != data["ids"][j:j+s.BS]:
                raise ValueError("Unpaired generated images")
    total = meta["n"]*len(meta["routes"])*len(meta["methods"])
    s.paths.write_once(DEST/meta["group"]/"complete.json",
                       dict(protocol=s.json_hash(meta), n=total, files=digest(meta)))


def metadata(group, check=True):
    info = s.read(DEST/group/"protocol.json")
    record = s.read(DEST/group/"complete.json")
    if (info["group"] != group or info["script"] != s.sha(__file__) or record["protocol"] != s.json_hash(info)
            or (check and record["files"] != digest(info))):
        raise ValueError("Unexpected generated image group")
    return info
