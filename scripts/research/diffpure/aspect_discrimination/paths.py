"""Root-relative run paths and pinned inputs for the aspect experiments."""
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advpur.common.artifacts import atomic_json, json_hash, file_hash
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import load_diffusion, DiffusionPurifier

BASE = ROOT / "outputs/diffpure/diagnostics/clean_transport_full_20261222"
OUT = ROOT / "outputs/diffpure/diagnostics/aspect_discrimination_20261222"
DOC = ROOT / "docs/research/diffpure/aspect_discrimination/results/"
PAIRS = ROOT / "data/derived/diffpure/mstar_soc/bridge_pairs_20261207"
RAW = Path("E:/edward/datasets/MSTAR_binary/dataset/soc/raw")
MOBILE = Path("E:/edward/models/classifiers/mstar/mstar_mobilenet_v1_20261201_195113_best.pt")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def source():
    spec = read(BASE / "protocol.json")
    recorded = read(ROOT / "docs/research/diffpure/clean_response_transport/results_20261222/protocol.json")
    if json_hash(spec) != recorded["collected"]["protocol"] or not spec["config"]["diffusion"]["use_ema"]:
        raise ValueError("Fixed DDIM source changed")
    return spec


def init(device, fraction):
    torch.set_num_threads(3)
    if torch.device(device).type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    OUT.mkdir(exist_ok=True, parents=True)
    DOC.mkdir(exist_ok=True, parents=True)


def split(spec, name):
    ds = make_dataset(spec["config"], name)
    if ds.content_sha256 != spec["splits"][name] or ds.classes != spec["classifier"]["classes"]:
        raise ValueError(f"Changed {name} split")
    return ds


def classifier(spec, device):
    model, info = load_classifier(spec["classifier"]["path"], device, spec["classifier"]["classes"])
    if info["sha256"] != spec["classifier"]["sha256"]:
        raise ValueError("Unexpected classifier")
    return model


def purifier(spec, device):
    cfg = spec["config"]
    model, process, info = load_diffusion(cfg, device)
    if info["sha256"] != spec["model"]["sha256"] or info["untrained"]:
        raise ValueError("Expected pinned native EMA")
    return DiffusionPurifier(model, process, cfg["diffusion"]["model"], cfg["purification"]).eval()


def write_once(path, spec):
    if path.exists() and read(path) != spec:
        raise ValueError(f"Stale protocol at {path}")
    atomic_json(path, spec)
