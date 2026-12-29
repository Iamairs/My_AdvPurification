"""Paired image readouts under cached ResNet, VGG and ViT PGD inputs."""
from __future__ import annotations

from collections import defaultdict

import torch

from ....common.artifacts import file_hash
from ....common.config import resolve_path
from ..reference_mechanism.image_measures import measures
from . import inference, readout, resources, sampled, specialist, validation
from .resources import read_json, tensor_digest

FOLDER = "vgg_vit200_v1"
RESNET = "resnet18"
GUIDES = (RESNET, *inference.EXTRA_READERS)
READERS = (RESNET, *specialist.DIMS)
SOURCES = ("clean", *GUIDES)
MODELS = ("input", "b0", "d1", "native", "shared", "direct75_120", "direct75_20")
ANCHORS = {"clean": "clean", RESNET: sampled.PGD}


def inputs(cfg, previous):
    chips, archive = sampled.cohort(cfg)
    fingerprint = chips.fingerprint
    original = previous["dataset"]
    if (cfg["profile"] != "benchmark" or len(chips) != 200
            or any(original[k] != v for k, v in fingerprint.items())
            or previous["settings"] != sampled.settings(cfg)):
        raise ValueError("Expected the original 200 test IDs, labels and numerical settings")
    sources = {"clean": chips.clean}
    archived = {}
    fingerprint["attacks"] = {}
    expected = original["attacks"][sampled.PGD]
    for key in GUIDES:
        sha = resources.READER if key == RESNET else specialist.classifier_settings(key)["sha256"]
        sources[key], archived[key], meta = sampled.fetch(archive, chips, key, sha, sampled.PGD)
        if meta["attack"] != expected["attack"] or (key == RESNET and meta != expected):
            raise ValueError("Different PGD settings or changed transfer control")
        fingerprint["attacks"][key] = dict(meta, source_classifier=sha)
    fingerprint["tensors"] = {k: tensor_digest([x]) for k, x in sources.items()}
    if (any(fingerprint["tensors"][k] != original["tensors"][route] for k, route in ANCHORS.items())
            or len(set(fingerprint["tensors"].values())) != len(SOURCES)):
        raise ValueError("Repeated or changed input tensors")
    return chips, sources, archived


def views(model, guides, x, z, entropy):
    """Generate one base image per input. All guidance branches start from that exact tensor."""
    if model is None:
        return {"input": x}, {}
    if not isinstance(model, readout.LinearRestore):
        return {"final": model(x, noise=z, brownian_entropy=entropy)}, {}
    pos, a = model.observe(x, z)
    neg, b = model.observe(x, -z)
    base = model.generate(x, z)
    target = (a+b)*.5
    references = {RESNET: model.classifier.backbone.fc(target)}
    images = {"unguided": base, RESNET: model.correct(base, target)}
    for key, guide in guides.items():
        target = .5*(guide.predict(pos)+guide.predict(neg))
        references[key] = specialist.logits(key, guide.classifier, target)
        images[key] = guide.correct(base, target)
    if any((images[key]-base).abs().max() > 6/255+1e-6 for key in GUIDES):
        raise ValueError("Correction exceeds the ten-step pixel bound")
    return images, references


@torch.no_grad()
def score(model, guides, readers, chips, source, field, settings, device):
    batch = settings["batch"]
    tracks = defaultdict(lambda: defaultdict(list))
    for start in range(0, len(chips), batch):
        s = slice(start, start+batch)
        clean, x, z = (v[s].to(device) for v in (chips.clean, source, field))
        images, references = views(model, guides, x, z, settings["seed"]+start)
        for key, logits in references.items():
            if logits.shape != (len(x), 10) or not logits.isfinite().all():
                raise ValueError("Invalid reference scores")
            tracks["reference"][key].extend(logits.argmax(1).tolist())
        for stage, image in images.items():
            if (image.shape != x.shape or not image.isfinite().all() or image.min() < 0 or image.max() > 1
                    or (model is not None and torch.equal(image, x))):
                raise ValueError("Invalid image or no purification")
            for key, net in readers.items():
                tracks[stage][key].extend(validation.predictions(net, image).tolist())
            for metric, values in measures(image, clean).items():
                tracks[stage][metric].extend(values.tolist())
    return {k: dict(v) for k, v in tracks.items()}


def replay(previous, chips, name, source, results, field_hash):
    """Verify overlapping routes against the old per-image decisions and image metrics."""
    folder = resolve_path(previous["output"])/name
    summary = folder/"validation.json"
    if file_hash(summary) != previous["results"][name]:
        raise ValueError("Old validation record changed")
    record = read_json(summary)
    if (record["protocol"]["field"] != field_hash
            or file_hash(folder/"sample_metrics.json") != record["records"]):
        raise ValueError("Noise field or comparison data changed")
    old = read_json(folder/"sample_metrics.json")
    if old["ids"] != chips.ids or old["labels"] != chips.labels.tolist():
        raise ValueError("Misaligned replay sample")
    route = ANCHORS[source]
    for stage, records in old["results"].items():
        tag = RESNET if stage == "final" and name in inference.SPECIALISTS else stage
        for key, values in records[route].items():
            if key != "change_rmse" and results[tag][key] != values:
                raise ValueError(f"Replay mismatch: {name}/{source}/{stage}/{key}")
    if name == "shared":
        path = folder/"specialists.json"
        if file_hash(path) != record["specialists"]:
            raise ValueError("Original shared readouts changed")
        old = read_json(path)
        if old["ids"] != chips.ids or old["labels"] != chips.labels.tolist():
            raise ValueError("Misaligned shared readout sample")
        for k in inference.EXTRA_READERS:
            control = old["results"][k][route]
            for tag, target, reader in (("unguided", "unguided", k), ("reference", "reference", k),
                                        (RESNET, "resnet_guided", k), (k, "matched", k), (k, "matched_by_resnet", RESNET)):
                if results[tag][reader] != control[target]:
                    raise ValueError(f"Shared control mismatch: {source}/{k}/{target}")
