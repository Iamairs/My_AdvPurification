"""Pinned inputs, physical device, and common paths for the trajectory bridge study."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"shared_restore"))
import study as s
import local_observations as data
import reference_masks
import panels
import diagnostics
import graph_step
import replay
from advpur.research.diffpure.trajectory_bridge import path, semantic

ROOT = s.paths.ROOT/"outputs/diffpure/diagnostics/trajectory_bridge_20261228"
DOC = s.paths.ROOT/"docs/research/diffpure/trajectory_bridge/results"
TEMP = Path(os.environ.get("ADVPUR_TRAJECTORY_CACHE", ROOT/"cache"))
if TEMP.drive and not TEMP.is_absolute():
    raise ValueError("Cache paths with a drive must include the root separator")
if not TEMP.is_absolute():
    TEMP = s.paths.ROOT/TEMP
DEVICE = "cuda:0"
BATCH = 10
SEED = 28171
PRIMARY = ("clean", "res8_pgd", "res8_autoattack")
DEV = ("clean", "pgd", "old")
READERS = ("res", "other", "mob", "vit", "swin", "vgg")
HISTORICAL = ("old_b0", "old_d1", "old_d0")


def setup():
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        raise ValueError("Select exactly one idle physical GPU by its UUID")
    spec = s.setup(DEVICE)
    torch.cuda.set_per_process_memory_fraction(.47, DEVICE)
    print("physical GPU", uuid, torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
    return spec


def make_runner(net, size):
    """Fixed inputs only. Capture only the forward evaluation of the U-Net."""
    holder = SimpleNamespace(backbone=net)
    run = replay.ExactReplay(lambda z, t: {"eps": net(z, t)[:, :1].contiguous()},
                             size, lambda: graph_step.cached_embedding(holder, DEVICE))
    return lambda z, t: run(z, t)["eps"]


def key(group, level):
    return f"{group}_{level}"


def random_normal(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def train_manifest(spec):
    full, digest = data.paired(spec, "train")
    ids = full["ids"]
    if (len(ids) != 2334 or set(ids) & set(s.read(s.paths.OUT/"cache/val/protocol.json")["ids"])
            or any(not item.startswith("train/") for item in ids)):
        raise ValueError("Unexpected calibration/training overlap")
    manifest = dict(split=spec["splits"]["train"], n=len(ids), paired=digest, ids=s.json_hash(ids),
                    clean=s.ct.fingerprint([full["raw"]]), observed=s.ct.fingerprint([full["raw_current"]]),
                    classifier=spec["classifier"]["sha256"], attack="archived PGD10 8/255")
    return full, manifest


def validation(spec):
    pack, digest = data.paired(spec, "val")
    ids, y = pack["ids"], pack["y"]
    cal, val = semantic.calibration_indices(ids, y.tolist())
    if (len(cal), len(val)) != (160, 253):
        raise ValueError("Wrong validation split")
    views = {rt: pack[src] for rt, src in zip(DEV, ("raw", "raw_current", "raw_old"), strict=True)}
    return dict(ids=ids, y=y, views=views, field=data.noise(pack, "val", DEVICE),
                support=reference_masks.get(spec, "val", ids), cal=cal, val=val, parent=digest)


def test(spec):
    pack = panels.pack()
    manifest = s.read(panels.DEST/"protocol.json")
    ids, y = pack["ids"], pack["y"]
    if (len(ids) != 2425 or len(set(ids)) != 2425 or s.json_hash(ids) != manifest["ids"]
            or s.json_hash(y.tolist()) != manifest["labels"] or manifest["data"] != s.PARENT
            or not all(i.startswith("test/") for i in ids) or tuple(pack["views"]) != panels.VIEWS):
        raise ValueError("Wrong fixed input panel")
    g = torch.Generator(device=DEVICE).manual_seed(772)
    field = torch.cat([torch.randn(z.shape, device=DEVICE, generator=g).cpu()
                       for z in pack["views"]["clean"].split(BATCH)])
    if s.ct.fingerprint([field]) != s.read(s.DOC/"shared_test.json")["noise"]:
        raise ValueError("Different historical noise replay")
    return dict(ids=ids, y=y, views=pack["views"], field=field, parent=s.json_hash(manifest),
                support=reference_masks.get(spec, "test", ids), cal=[], val=list(range(len(ids))))


def subset(pack, indices):
    return dict(ids=[pack["ids"][i] for i in indices], y=pack["y"][indices],
                views={rt: x[indices] for rt, x in pack["views"].items()}, parent=pack["parent"],
                field=pack["field"][indices], support=pack["support"][indices])


def reference_field(pack, split, seed=SEED):
    offset = {"cal": 0, "dev": 1, "test": 2}[split]
    return random_normal(pack["field"].shape, seed+offset)


def old_weights(net, group):
    code = group.removeprefix("old_")
    source = s.paths.ROOT/"docs/research/sar_structure/figures/clean_preservation_20261209/provenance.json"
    location = s.paths.ROOT/"outputs/diffpure/research_clean_preservation/study_20261208/training"/code/"last.pt"
    fingerprint = s.read(source)["protocol"]["models"][code]["sha256"]
    if s.sha(location) != fingerprint:
        raise ValueError("Mismatched paired legacy checkpoint")
    checkpoint = torch.load(location, map_location="cpu", weights_only=True)
    if (checkpoint["step"] != 10000 or checkpoint["profile"] == "smoke"
            or checkpoint["format"] != "advpur_diffusion_v1"):
        raise ValueError("Need the 10k matched model")
    net.load_state_dict(checkpoint["ema_state_dict"], strict=True)
    return fingerprint
