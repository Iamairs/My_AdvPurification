"""Paired evaluation of frozen readers on transient images. No fitting on evaluation chips."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.config import ROOT
from ...reference_mechanism.image_measures import measures
from .. import first_geometry as fg, inference, readout, resources, specialist
from ..resources import read_json, tensor_digest
from . import probes as pr, protocol as p


def affine(key, classifier):
    m = classifier.backbone
    if key == "resnet18":
        return m.fc
    if key == "mobilenet_v1":
        return m[-1]
    if key == "vgg19":
        return m.classifier[-1]
    if key == "vit_tiny_patch16":
        return m.head
    raise ValueError("Unknown linear MSTAR backbone")


def readers(bundle, net, device):
    result = {p.READERS[0]: net}
    for key in p.READERS[1:]:
        m, info = specialist.classifier_for(key, bundle["train"].fingerprint, device)
        if info["sha256"] != bundle["identity"]["readers"][key]:
            raise ValueError("Reader mismatch")
        result[key] = m
    if any(m.training or any(v.requires_grad for v in m.parameters()) for m in result.values()):
        raise ValueError("Evaluation requires frozen models")
    return result


def linear(net, key):
    head = affine(key, net)
    if not isinstance(head, torch.nn.Linear) or head.out_features != 10:
        raise ValueError("Unexpected classifier head")
    weight = head.weight.detach().T.cpu().double()
    bias = head.bias.detach().cpu().double() if head.bias is not None else weight.new_zeros(10)
    return weight, bias


def descriptor(net, key, image):
    """Capture the input of the real affine head, without applying normalization again."""
    head = affine(key, net)
    record = []
    handle = head.register_forward_pre_hook(lambda _, args: record.append(args[0]))
    try:
        logits = net(image)
    finally:
        handle.remove()
    v, = record
    if v.shape != (len(image), head.in_features) or logits.shape != (len(image), 10):
        raise ValueError("Invalid feature tap")
    torch.testing.assert_close(head(v), logits, rtol=0, atol=0)
    return v, logits


def cat(rows):
    return {k: torch.cat(v) for k, v in rows.items()}


@torch.no_grad()
def collect(networks, inputs, z, render, device, *, reference=None, keep_images=False):
    """Collect only a single group at a time. Feature matrices and images stay in memory."""
    features, logits, info, images, aux = (defaultdict(list) for _ in range(5))
    order = None
    if z.shape != inputs.shape:
        raise ValueError("Unpaired noise")
    for s in p.batches(inputs):
        a, b = inputs[s].to(device), z[s].to(device)
        batch, extra = render(s, a, b)
        if order is None:
            order = list(batch)
        if list(batch) != order:
            raise ValueError("Inconsistent stage order")
        for name, value in extra.items():
            aux[name].append(value.detach().cpu())
        for name, image in batch.items():
            if (image.shape != a.shape or image.dtype != torch.float32
                    or not image.isfinite().all() or image.min() < 0 or image.max() > 1):
                raise ValueError("Expected finite [0,1] fp32 inputs")
            if keep_images:
                images[name].append(image.cpu())
            if reference is not None:
                metrics = measures(image, reference[s].to(device))
                metrics["change"] = (image-a).flatten(1).square().mean(1).sqrt()*255
                for k, values in metrics.items():
                    info[name, k].append(values.cpu())
            for key, net in networks.items():
                h, y = descriptor(net, key, image)
                features[name, key].append(h.cpu())
                logits[name, key].append(y.cpu())
    result = dict(stages=order, features=cat(features), logits=cat(logits), metrics=cat(info),
                  images=cat(images), aux=cat(aux))
    if any(len(x) != len(inputs) or not x.isfinite().all() for tag in ("features","logits","metrics","aux")
           for x in result[tag].values()):
        raise ValueError("Incomplete or nonfinite descriptors")
    return result


def models(train, labels, *, alternate=None, pgd=None, diagnostics=()):
    result = {}
    for pair, values in train["features"].items():
        alt = None
        if alternate is not None and pair in alternate[0]["features"]:
            alt = (alternate[0]["features"][pair], alternate[1])
        dirty = None if pgd is None else pgd["features"].get(pair)
        result[pair] = pr.fit(values, labels, alt=alt, pgd=dirty, diagnostics=pair[0] in diagnostics)
    return result


def raw(s, x, z):
    return {"raw": x}, {}


def baseline(networks, train, device):
    samples = collect(networks, train.clean, torch.zeros_like(train.clean), raw, device)
    return models(samples, train.labels)


def describe(all_models, keys):
    rows = []
    for (name, reader), model in all_models.items():
        if name not in keys:
            continue
        ref = all_models["raw", reader]
        rows.append(dict(stage=name, reader=reader, width=len(model["mean"]), heads=list(model["heads"]),
                         between=model["separation"], within=model["within"],
                         clean_bias=float((model["mean"]-ref["mean"]).norm()),
                         relative_bias=float((model["mean"]-ref["mean"]).norm()/ref["separation"])))
    return rows


def evaluate(networks, data, clean, all_models, y, *, extra=None):
    """Save per-chip decisions and distances, never test features or input pixels."""
    results = {}
    for stage in data["stages"]:
        metrics = {m: v for (tag, m), v in data["metrics"].items() if tag == stage}
        readers_out = {}
        for key, net in networks.items():
            pair = (stage, key)
            ref = clean["features"][pair]
            model = all_models[pair]
            feat = data["features"][pair]
            logits = pr.decisions(feat, model, all_models["raw", key], linear(net, key))
            logits["original"] = data["logits"][pair]
            pred = {name: v.argmax(1).byte() for name, v in logits.items()}
            item = dict(pred=pred, geom=pr.movement(ref, feat, model, y))
            item["geom"]["original_gap"] = pr.margins(logits["original"].double(), y).amin(1)
            if not all(torch.isfinite(v).all() for v in item["geom"].values()):
                raise ValueError("Nonfinite geometry")
            readers_out[key] = item
        results[stage] = dict(metrics=metrics, readers=readers_out)
    return dict(stages=results, extra=extra or {})


def routes():
    for attack in p.ATTACKS:
        for source in p.READERS:
            yield source, attack


def filename(root, source=None, attack=None):
    return root/("clean.pt" if source is None else source+"_"+attack+".pt")


def code(*files):
    return {Path(path).resolve().relative_to(ROOT).as_posix(): file_hash(path) for path in files}


def stamp(bundle, phase, policy, device, fields, *dependencies, **settings):
    return dict(protocol=json_hash(bundle["identity"]), phase=phase, arithmetic=policy, settings=settings,
                device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                code=code(__file__, p.__file__, pr.__file__, fg.__file__, fg.tr.__file__, readout.__file__,
                          specialist.__file__, inference.__file__, resources.__file__, *dependencies),
                fields={k: tensor_digest([v]) for k,v in fields.items()})


def record(root, stamp, stats, **extra):
    target = root/"index.json"
    payload = dict(stamp=stamp, models=stats, **extra)
    if target.exists():
        if read_json(target) != payload:
            raise ValueError(f"Run identity changed at {target}")
    else:
        atomic_json(target, payload)


def persist(path, stamp, results):
    key = dict(stamp=json_hash(stamp), group=path.stem)
    p.stamped_save(path, results, key)
    return restore(path, stamp)


def restore(path, stamp):
    return p.cached(path, dict(stamp=json_hash(stamp), group=path.stem))


def report(root, source, attack, results, y, start, stages):
    import time
    counts = []
    for name in stages:
        pred = results["stages"][name]["readers"][source]["pred"]
        counts.append(name+"="+"/".join(str(int((pred[h] == y).sum())) for h in ("original", "probe")))
    print(root.name, source, attack, "original/probe", *counts, round(time.monotonic()-start, 1), "s", flush=True)
