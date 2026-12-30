"""Frozen observations. No attack generation, feature fitting, or image correction."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time

import torch

from .....common.artifacts import file_hash, json_hash
from .....common.config import resolve_path
from .. import first_geometry as fg, inference, readout, resources, sampled
from ..cross_attack import diagnostics, response
from ..resources import read_json, tensor_digest
from ..spatial import protocol

ROOT = inference.RECORDS.parent / "layer_recovery"
OLD = inference.RECORDS / "first_geometry"
STEPS = (1, 5, 10, 15, 20)
SINGLE = ("noise100", "first", "train_zero", "q140")
MODELS = {"shared": ("ddim", 180), "direct75_120": ("direct", 120)}
STAGES = (*SINGLE, *(f"{name}{i:02}" for name, _ in MODELS.values() for i in STEPS))
SHAPES = ((64, 32, 32), (128, 16, 16), (256, 8, 8), (512, 4, 4))
BATCH = 10
SECOND = 161030


def inputs(cfg):
    old = read_json(OLD / "protocol.json")
    meta = old["protocol"]
    sweep = read_json(OLD / "sweep.json")
    ref = read_json(inference.RECORDS / "vgg_vit200.json")
    previous = read_json(inference.RECORDS / "sample200.json")
    report = read_json(inference.RECORDS / "training.json")
    data = resources.read_chips(cfg)["train"]
    idx = fg.subset(data.labels)
    bank, labels, ids = data.clean[idx], data.labels[idx], [data.ids[i] for i in idx]
    test, archive = sampled.cohort(cfg)
    attack, original, record = sampled.fetch(archive, test, "resnet18", resources.READER, sampled.PGD)
    expected = dict(**record, source_classifier=resources.READER)
    if (len(bank) != 500 or len(test) != 200 or set(ids) & set(test.ids)
            or json_hash(test.ids) != meta["test_ids"] or json_hash(ids) != meta["train_ids"]
            or meta["classifier"] != resources.READER or expected != meta["archive"]["resnet18"]
            or previous["dataset"]["tensors"][sampled.PGD] != tensor_digest([attack])
            or previous["dataset"]["tensors"]["clean"] != tensor_digest([test.clean])
            or report["stages"]["shared"]["sha256"] != meta["weights"]
            or sweep["original"] != old["sha256"] or report["pairs"] != meta["paired_train"]
            or cfg["profile"] != "benchmark" or not torch.equal(test.labels, torch.arange(10).repeat(20))):
        raise ValueError("Frozen probe and cached input identities must agree")
    # Prior descriptors are optional replay checks. They are not the source of new features.
    cache = resolve_path(cfg["linear_retraining"]["output"]) / "first_geometry_v1/probe.pt"
    payload = None
    if cache.is_file():
        if file_hash(cache) != old["sha256"]:
            raise ValueError("Changed prior pooled descriptors")
        payload = torch.load(cache, weights_only=True, map_location="cpu")["descriptors"]
    return dict(train=bank, labels=labels, ids=ids, x=test.clean, a=attack, truth=test.labels,
                test_ids=test.ids, archived=original, meta=meta, report=report, gain=sweep["training_gain"],
                earlier=ref["decisions"], calibrated=sweep["decisions"]["train_zero"], pooled=payload,
                classes=data.fingerprint["classes"], seed=sampled.settings(cfg)["seed"])


def fields(data, device):
    keys = {"train": fg.TRAIN_SEED, "main": data["seed"], "independent": SECOND}
    z = {name: readout.fields(data["train" if name == "train" else "x"], seed, 48, device)
         for name, seed in keys.items()}
    digests = {k: tensor_digest([v]) for k, v in z.items()}
    if (digests["train"] != data["meta"]["train_field"] or digests["main"] != data["meta"]["test_field"]
            or len(set(digests.values())) != len(z)):
        raise ValueError("Wrong or duplicated random field")
    return z, dict(seeds=keys, hashes=digests, chunk=48)


def groups(data, z):
    """Pair by ID. 'other' uses an unpaired same-class clean chip but exactly the primary noise."""
    x, a = data["x"], data["a"]
    y = data["truth"]
    if not torch.equal(y.roll(10), y) or len(y) < 20 or x.shape != a.shape or len(x) != len(y):
        raise ValueError("Expected interleaved, balanced classes for the donor control")
    return {"train": (data["train"], z["train"]), "x": (x, z["main"]), "a": (a, z["main"]),
            "x2": (x, z["independent"]), "a2": (a, z["independent"]), "other": (x.roll(10, 0), z["main"])}


def trajectory(pur, x, z, prefix, level):
    if ((pur.noise_steps, pur.steps, pur.sampler, pur.rounds) != (level, 20, "ddim", 1)
            or pur.sampling["ddim_eta"] != 0 or x.shape != z.shape):
        raise ValueError("Expected matched DDIM-20 without extra rounds")
    t = torch.full((len(x),), level-1, device=x.device, dtype=torch.long)
    state = pur.process.q_sample(2*x-1, t, noise=z)
    estimates = {}
    index = 0

    def tap(value):
        nonlocal index
        index += 1
        if index in STEPS:
            estimates[f"{prefix}{index:02}"] = ((value+1)*.5).clamp(0, 1)
        return value

    final = ((pur._reverse(state, denoised_fn=tap)+1)*.5).clamp(0, 1)
    if index != 20:
        raise ValueError("Incomplete DDIM trajectory")
    torch.testing.assert_close(final, estimates[prefix+"20"], rtol=0, atol=0)
    return estimates


def taps(net, x):
    """Keep the four spatial outputs of the real frozen network, before global pooling."""
    outputs = []
    handles = [layer.register_forward_hook(lambda m, args, out: outputs.append(out))
               for layer in (net.backbone.layer1, net.backbone.layer2, net.backbone.layer3, net.backbone.layer4)]
    try:
        logits = net(x)
    finally:
        for handle in handles:
            handle.remove()
    if tuple(tuple(v.shape[1:]) for v in outputs) != SHAPES:
        raise ValueError("Unexpected ResNet-18 stages")
    pooled = [v.mean((2, 3)) for v in outputs]
    torch.testing.assert_close(net.backbone.fc(pooled[-1]), logits, atol=1.e-5, rtol=1.e-5)
    return outputs, pooled, logits.argmax(1)


def extract(net, images, device):
    rows = defaultdict(list)
    for batch in images.split(BATCH):
        x = batch.to(device)
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Invalid image range")
        maps, vectors, pred = taps(net, x)
        for k, (feature, mean) in enumerate(zip(maps, vectors, strict=True), 1):
            rows[k].append(feature.cpu())
            rows[-k].append(mean.cpu())
        rows[0].append(pred.cpu())
    return {k: torch.cat(v) for k, v in rows.items()}


def replay(tag, maps, data):
    checks = {}
    for key, src in (("x", "clean"), ("a", "resnet18")):
        now = maps[key][0]
        if tag == "raw" and key == "a":
            torch.testing.assert_close(now, data["archived"].long(), atol=0, rtol=0)
        if tag in ("raw", "ddim20", "direct20"):
            name = {"raw": "input", "ddim20": "shared", "direct20": "direct75_120"}[tag]
            prior = data["earlier"][name][src]["input" if tag == "raw" else "unguided"]["resnet18"]
        elif tag == "train_zero":
            prior = data["calibrated"]["fc_clean" if key == "x" else "fc_pgd"]
        else:
            continue
        if "".join(map(str, now.tolist())) != prior:
            raise ValueError(f"Changed frozen predictions {tag}/{key}")
        checks[key] = len(prior)
    bank = data["pooled"]
    if bank is not None and "feat_"+tag in bank["train"]:
        for key, src in (("train", "train"), ("x", "clean"), ("a", "resnet18")):
            v = torch.cat([maps[key][-k] for k in range(1, 5)], 1)
            torch.testing.assert_close(v, bank[src]["feat_"+tag], atol=0, rtol=0)
            checks[key+"_pooled"] = len(v)
    return checks


def collect(name, data, streams, device):
    """Emit one stage at a time. The transient images never leave RAM."""
    prefix, level = MODELS[name]
    model, net = inference.load_trained(name, device)
    pur = model.purifier
    if any(m.training or any(p.requires_grad for p in m.parameters()) for m in (net, model)):
        raise ValueError("Unexpected trainable model")
    if name == "shared":
        obs = response.Observation(pur, data["gain"], data["train"], device)
        render = obs.render(SINGLE[:3])
    images = defaultdict(dict)
    start = time.monotonic()
    for key, (batch, field) in streams.items():
        chunks = defaultdict(list)
        for x, z in zip(batch.split(BATCH), field.split(BATCH), strict=True):
            x, z = x.to(device), z.to(device)
            views = trajectory(pur, x, z, prefix, level)
            if name == "shared":
                singles, _ = render(None, x, z)
                views.update(singles)
                views["q140"] = diagnostics.clean_estimate(pur, x, z, 140).clamp(0, 1)
            for tag, image in views.items():
                chunks[tag].append(image.cpu())
        for tag, v in chunks.items():
            images[tag][key] = torch.cat(v)
        print("observed", name, key, len(batch), round(time.monotonic()-start, 1), "s", flush=True)
    for tag in STAGES:
        if tag in images:
            yield tag, net, images.pop(tag)
