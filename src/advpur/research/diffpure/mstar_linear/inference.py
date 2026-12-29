"""Load an audited purifier without fetching any training, validation or attack images."""
from __future__ import annotations

from ....common.artifacts import file_hash
from ....common.config import ROOT, resolve_path
from ....common.models.classifier import load_classifier
from . import readout, resources, specialist, training, validation
from .resources import read_json

RECORDS = ROOT/"docs/research/diffpure/mstar_linear/results"


def load_trained(name: str, device="cpu"):
    """Return (purifier, frozen ResNet-18). The caller controls autograd and the random draws."""
    cfg = resources.configuration()
    if name not in {"native", *training.stages(cfg)}:
        raise ValueError("Unknown linear MSTAR purifier")
    report = read_json(RECORDS/"training.json")
    if (report["version"] != resources.VERSION or report["manifest"] != resources.MANIFEST
            or report["classifiers"]["resnet18"] != resources.READER):
        raise ValueError("Only audited linear MSTAR weights are supported")
    directory = resolve_path(cfg["linear_retraining"]["output"])/name
    stage = report["stages"][name]
    path = resolve_path(stage["path"])
    if file_hash(path) != stage["sha256"]:
        raise ValueError("Purifier differs from the audited checkpoint")
    train = read_json(RECORDS/"classifiers.json")["splits"]["train"]
    if name in report["readouts"]:
        observed = read_json(directory/"reader.json")["identity"]["train"]
        if (file_hash(directory/"reader.pt") != report["readouts"][name]["sha256"]
                or {k: v for k, v in observed.items() if k != "root"} != train):
            raise ValueError("Readout differs from the audited training set or weights")
    classifier, _ = load_classifier(cfg["classifier"]["checkpoint"], device, train["classes"],
                                    expected_data=train, settings=cfg["classifier"])
    return validation.assemble(cfg, None, classifier, name, path, directory, device), classifier


def load_specialist(key, device="cpu", *, shared=None):
    """Return a matched clean-feature regressor and classifier using the one shared EMA."""
    cfg = resources.configuration()
    if key not in specialist.DIMS:
        raise ValueError("Use load_trained for the original ResNet-18 route")
    if shared is None:
        shared, _ = load_trained("shared", device)
    train = read_json(RECORDS/"classifiers.json")["splits"]["train"]
    report = read_json(RECORDS/"training.json")
    record = read_json(RECORDS/"specialists.json")["readouts"][key]
    checkpoint = resolve_path(report["stages"]["shared"]["path"])
    directory = checkpoint.parent/specialist.FOLDER/key
    identity = specialist.identity(cfg, key, train, checkpoint)
    if (identity != record["identity"] or identity["diffusion"] != report["stages"]["shared"]["sha256"]
            or record["field"] != report["readouts"]["shared"]["field"]
            or record["sha256"] != file_hash(directory/"reader.pt")
            or resources.tensor_digest(shared.purifier.model.state_dict().values()) != report["stages"]["shared"]["ema"]):
        raise ValueError("Unverified specialist classifier, features or U-Net")
    classifier, _ = specialist.classifier_for(key, train, device)
    reader = readout.load_readout(directory, identity, device)
    settings = identity["settings"]
    model = specialist.SpecialistRestore(shared.purifier, classifier, reader, key,
                                         settings["actual"], settings["condition"])
    return model.eval().requires_grad_(False), classifier
