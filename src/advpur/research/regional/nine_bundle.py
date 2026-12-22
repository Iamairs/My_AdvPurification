"""Self-contained real-image inference with only the exported, verified model files."""

import json

import torch

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.models.classifier import load_classifier

from .bundle import load_bundle
from .consistency import ConsistencyGate
from .nine import GridPurifier
from .spatial import SpatialEvidence


def read_manifest(folder):
    root = resolve_path(folder)
    spec = json.loads((root / "regional.json").read_text(encoding="utf8"))
    if spec["format"] != "advpur_regional_nine_v1":
        raise ValueError("Expected a 9-call regional archive")
    if file_hash(root / "policy.json") != spec["files"]["policy.json"]:
        raise ValueError("Changed bridge settings")
    base = json.loads((root / "policy.json").read_text(encoding="utf8"))
    if (
        spec["classifier"] != base["classifier"]
        or spec["prior"] != base["prior"]
        or spec["texture"] != base["source_texture"]
        or spec["grid"] != base["grid"]
        or spec["high"] != base["high"]
        or base["eta"] != 0.0
        or len(spec["grid"]) != 10
    ):
        raise ValueError("Different classifier, gate or bridge EMA")
    return root, spec, base


def options(folder):
    """List exactly the exported variants and their allowed readouts."""
    _, spec, _ = read_manifest(folder)
    return {key: list(value["methods"]) for key, value in spec["paths"].items()}


def load_nine(folder, *, path, method, device="cpu", bf16=False):
    """Returns a purifier with its own .classifier for reading the purified image."""
    root, spec, base = read_manifest(folder)
    if path not in spec["paths"] or method not in spec["paths"][path]["methods"]:
        raise ValueError("Unknown regional method, check options(folder)")
    setting = spec["paths"][path]
    name = setting["methods"][method]["rule"]
    post = setting["methods"][method]["post"]
    rule = spec["rules"][name]
    gate, layout, _ = rule
    common = load_bundle(root, device=device, layout="uniform", floor=1, bf16=bf16)

    def checked(filename):
        file = root / filename
        if spec["files"][filename] != file_hash(file):
            raise ValueError(f"Changed inference file {filename}")
        return file

    gain = spec["gain"] if post in ("_gain", "_both") else None
    protect = spec["protect"] if post in ("_protect", "_both") else None
    spatial = None
    if layout in ("zone", "joint", "guard") or protect:
        spatial = SpatialEvidence()
        spatial.load_state_dict(
            torch.load(checked("spatial.pt"), map_location="cpu", weights_only=True)
        )
        spatial.to(device=device, memory_format=torch.channels_last)
    cue = None
    if gate not in ("base", "fixed"):
        calibration = torch.load(
            checked("cues.pt"), map_location="cpu", weights_only=True
        )
        cue = ConsistencyGate(gate, calibration[gate], spec["correction"]).to(device)
    second = None
    if gate == "two":
        second, info = load_classifier(
            checked("second.pt"), device, expected_classes=base["classes"]
        )
        if info["sha256"] != spec["source_classifier"]:
            raise ValueError("Wrong secondary readout")
    lock = {
        "grid": spec["grid"],
        "high": spec["high"],
        "eta": setting["eta"],
        "variance": setting["variance"],
    }
    return (
        GridPurifier(
            common.prior,
            common.evidence.net,
            lock,
            rule,
            classifier=common.classifier,
            spatial=spatial,
            cue=cue,
            second=second,
            gain=gain,
            protection=protect,
            bf16=bf16,
        )
        .eval()
        .requires_grad_(False)
    )
