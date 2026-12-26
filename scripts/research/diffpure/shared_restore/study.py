"""Inputs and identity checks for the single-prior study. Reuse the pinned SOC archives."""
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"reference_mechanism"))
from common import (DOC as PRIOR, OUT as CACHE, begin, capture, gpu_memory, json_hash, load, paths,
                    read, read_csv, save, sha, tr, valid, write_rows)
import capacity_endpoint as dual
import capacity_train as ct
import sweep
import classifier_swap as sw
from advpur.common.models import diffusion
from advpur.research.diffpure import layer_guidance
from advpur.research.diffpure.reference_mechanism import ablation, conditioned, feedback
from advpur.research.diffpure.shared_restore import shared

ROOT = paths.ROOT/"outputs/diffpure/diagnostics/shared_restore_20261226"
DOC = paths.ROOT/"docs/research/diffpure/shared_restore/results"
TEST = ("clean", "res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack")
DEV = ("clean", "pgd")
BS = 10
SEED = 42026
PARENT = "a35ce8a00cc03b9c05347892664956e170ca888706926796163d9e32a747b550"


def setup(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    if device != "cpu" and (device != "cuda:0" or torch.cuda.device_count() != 1):
        raise ValueError("Expose only one physical GPU via CUDA_VISIBLE_DEVICES")
    spec = begin(device, .25)
    if json_hash(spec) != PARENT:
        raise ValueError("Unexpected data")
    ROOT.mkdir(exist_ok=True, parents=True)
    DOC.mkdir(exist_ok=True, parents=True)
    return spec


def cohort(spec, split, device):
    pack = sweep.cohort(spec, split, device)
    if split == "test":
        archive = read(paths.BASE/"transfer/protocol.json")
        if archive["source"] != PARENT or read(paths.BASE/"transfer.json")["protocol"] != json_hash(archive):
            raise ValueError("Transfer input provenance changed")
        pack = sw.cases(spec, pack, archive)
    ids, y, views, field = pack
    n = {"train": 2334, "val": 413, "test": 2425}[split]
    if len(set(ids)) != n or len(ids) != n or len(y) != n or field.shape != (n, 1, 128, 128):
        raise ValueError("Unexpected image shape or cohort")
    if split == "test" and json_hash(ids) != read(dual.DEST/"protocol.json")["split"]:
        raise ValueError("Wrong test order")
    return ids, y, views, field


def prior(spec, device, seed=SEED):
    info = read(PRIOR/"capacity.json")
    manifest = {r["mode"]: r for r in read_csv(PRIOR/f"capacity_{seed}_models.csv")}
    conf = read(PRIOR/f"capacity_{seed}_eval.json")
    if (conf["models"] != json_hash(manifest) or conf["parent"] != json_hash(info)
            or info != ct.protocol(spec, info["device"]) or info["objective"] != "epsilon_only"):
        raise ValueError("Denoising provenance changed")
    path, key = ct.checkpoint(info, "varied", seed, ct.STEPS)
    checkpoint = load(path, key)
    entry = manifest["varied"]
    if sha(path) != entry["sha256"] or checkpoint["step"] != ct.STEPS:
        raise ValueError("Wrong checkpoint")
    # Construct only one network. The original DDIM prior is never loaded here.
    unet, process = diffusion.build_diffusion(info["model"], device)
    unet.load_state_dict(checkpoint["ema"], strict=True)
    if ct.fingerprint(unet.parameters()) != entry["ema"]:
        raise ValueError("Different EMA parameters")
    pur = diffusion.DiffusionPurifier(unet, process, info["model"], spec["config"]["purification"])
    return pur.eval().requires_grad_(False), entry


def model(spec, device):
    net = paths.classifier(spec, device)
    pur, entry = prior(spec, device)
    reader, identity = dual.readout(spec, device)
    target = read(dual.DEST/"protocol.json")["identity"]
    if (not all(target[k] == v for k, v in identity.items()) or target["ema"] != entry["ema"]
            or target["classifier"] != spec["classifier"]["sha256"] or dual.MODEL != SEED):
        raise ValueError("Observer differs from the previously frozen 42026/2501 pair")
    module = shared.SharedRestore(pur, net, reader).eval().requires_grad_(False)
    params = sum(v.numel() for v in module.purifier.model.parameters())
    if params != 23777218:
        raise ValueError("Wrong network size")
    return module, dict(**identity, ema=entry["ema"], checkpoint=entry["sha256"], classifier=target["classifier"],
                        parameters=params, reader_parameters=sum(p.numel() for p in reader.parameters()))


def signatures(*files):
    return {Path(f).stem: sha(f) for f in files}


def protocol(spec, module_identity):
    return dict(parent=PARENT, splits=spec["splits"], classes=spec["classifier"]["classes"],
                noise_training=read(PRIOR/"capacity.json"), model=module_identity,
                process=spec["config"]["purification"], device="cuda:0", torch=str(torch.__version__),
                reference=[100, 180], reader_seed=2501, batch=BS, steps=10, strength=.6,
                training_labels=False, prior_dual=json_hash(read(dual.DEST/"protocol.json")),
                code=signatures(__file__, shared.__file__, diffusion.__file__, layer_guidance.__file__,
                                ablation.__file__, conditioned.__file__, feedback.__file__, tr.__file__,
                                dual.__file__, sweep.__file__, sw.__file__))
