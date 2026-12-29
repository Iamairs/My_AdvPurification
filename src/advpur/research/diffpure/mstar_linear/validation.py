"""One paired draw per original image for a tiny smoke fixture or the fixed test sample."""
from __future__ import annotations

from collections import defaultdict
import copy
import hashlib
import time

from PIL import Image
import torch

from ....common.artifacts import atomic_json, file_hash, json_hash
from ....common.models.diffusion import load_diffusion
from ....methods.diffpure.sde import SDEPurifier
from ..reference_mechanism.image_measures import measures
from . import readout, sampled, training
from .resources import read_json, tensor_digest


def assemble(cfg, data, classifier, name, checkpoint, folder, device, *, fit=False):
    """Return the differentiable model used to generate validation images."""
    conf = copy.deepcopy(cfg)
    conf["diffusion"]["checkpoint"] = str(checkpoint)
    unet, process, _ = load_diffusion(conf, device)
    if name in ("native", "b0", "d1"):
        # Keep the native solver intact and explicitly restrict the classifier interface to [0,1].
        settings = dict(cfg["purification"], noise_steps=120, sampling_steps=120, clip_sde_output=True)
        return SDEPurifier(unet, cfg["diffusion"]["model"], settings).eval().requires_grad_(False)
    level = training.stages(cfg)[name]["level"]
    purifier = readout.sampler(unet, process, cfg, level)
    params = cfg["linear_retraining"]["readout"]
    if fit:
        reader = readout.fit(cfg, purifier, classifier, data["train"], checkpoint, folder, device)
    else:
        identity = readout.reader_identity(cfg, data["train"].fingerprint if data else read_json(
            folder/"reader.json")["identity"]["train"], checkpoint)
        reader = readout.load_readout(folder, identity, device)
    model = readout.LinearRestore(purifier, classifier, reader, params["actual"], params["condition"])
    return model.eval().requires_grad_(False)


def compare(prediction, raw, labels):
    if prediction.shape != labels.shape or raw.shape != labels.shape:
        raise ValueError("Misaligned validation predictions")
    hit, original = prediction == labels, raw == labels
    return dict(correct=int(hit.sum()), recovered=int((hit & ~original).sum()),
                lost=int((~hit & original).sum()), input_correct=int(original.sum()))


def summarize(items, raw, labels):
    result = {}
    for name, routes in items.items():
        total = {}
        for route, records in routes.items():
            metrics = {}
            for key, values in records.items():
                if len(values) != len(labels) or not values.isfinite().all():
                    raise ValueError("Incomplete or non-finite validation record")
                if key in ("resnet18", "mobilenet_v1"):
                    metrics[key] = compare(values, raw[route][key], labels)
                    metrics[key]["both_correct"] = int(((routes["clean"][key] == labels) & (values == labels)).sum())
                else:
                    metrics[key] = float(values.double().mean())
            total[route] = metrics
        result[name] = total
    return result


def example_indices(chips):
    # Preselect one stable ID for every class, independent of all predictions.
    return sorted(min((i for i, v in enumerate(chips.labels.tolist()) if v == label),
                      key=lambda i: hashlib.sha256(chips.ids[i].encode()).digest())
                  for label in sorted(set(chips.labels.tolist())))


def predictions(reader, x):
    logits = reader(x)
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid classification scores")
    return logits.argmax(1)


def sources_for(cfg, chips, name, sources):
    if cfg["profile"] == "smoke":
        if chips.fingerprint["split"] != "val" or sources is not None or len(chips) != 2:
            raise ValueError("Smoke requires two validation images")
        return cfg["linear_retraining"]["validation"], {"clean": chips.clean, "pgd10": chips.observed}
    if (cfg["profile"] != "benchmark" or chips.fingerprint["split"] != "test"
            or len(chips) != 10*sampled.PER_CLASS or json_hash(chips.ids) != chips.fingerprint["sample_ids_sha256"]
            or sources is None or set(sources) != set(sampled.routes("input"))):
        raise ValueError("Expected the fixed test sample and all five archived inputs")
    subset = {route: sources[route] for route in sampled.routes(name)}
    if (not torch.equal(chips.clean, subset["clean"]) or
            any(tensor_digest([x]) != chips.fingerprint["tensors"][key] for key, x in subset.items())):
        raise ValueError("Changed or reordered sampled inputs")
    return sampled.settings(cfg), subset


@torch.no_grad()
def validate(cfg, chips, model, readers, name, checkpoint, pairs, folder, device, *, sources=None, arithmetic=None,
             comparison=None):
    plan, sources = sources_for(cfg, chips, name, sources)
    if plan.get("arithmetic") and (arithmetic or {}).get("policy") != plan["arithmetic"]:
        raise ValueError("Mismatched evaluation arithmetic")
    batch = plan["batch"]
    field = readout.fields(chips.clean, plan["seed"], 48, device)
    target = folder/"validation.json"
    sample_file = folder/"sample_metrics.json"
    image_file = folder/"examples.png"
    selected = example_indices(chips)
    examples = {}
    is_shared = isinstance(model, readout.LinearRestore)
    protocol = dict(profile=cfg["profile"], method=name, dataset=chips.fingerprint,
                    classes=chips.fingerprint["classes"], pairs=pairs["sha256"], validation=plan,
                    source=file_hash(checkpoint) if checkpoint else None,
                    readout=file_hash(checkpoint.parent/"reader.pt") if is_shared else None,
                    classifiers={k: info["sha256"] for k, (_, info) in readers.items()},
                    routes=list(sources), arithmetic=arithmetic,
                    field=tensor_digest([field]), code=file_hash(__file__),
                    initial_level=model.purifier.noise_steps if is_shared else (model.noise_steps if model else 0),
                    reverse_steps=20 if is_shared else (model.nfe if model else 0),
                    correction_steps=10 if is_shared else 0, correction_step_gray=.6 if is_shared else 0.,
                    clip_output=True, examples=[chips.ids[i] for i in selected])
    if comparison is not None:
        if name != "shared" or not is_shared or plan["split"] != "test":
            raise ValueError("Specialists can only use the shared test path")
        protocol["specialists"] = comparison.binding()
    if target.exists():
        result = read_json(target)
        if (result["protocol"] != protocol or result["records"] != file_hash(sample_file)
                or (comparison is not None and result["specialists"] != file_hash(folder/"specialists.json"))
                or result["preview"] != file_hash(image_file)):
            raise ValueError("Inconsistent validation artifacts")
        return result
    controls = comparison.Comparison(model, device) if comparison is not None else None
    started = time.monotonic()
    measures_by_route = defaultdict(dict)
    if name != "input":
        record = read_json(folder.parent/"input/sample_metrics.json")
        if record["ids"] != chips.ids or record["labels"] != chips.labels.tolist():
            raise ValueError("Mismatched unpurified samples")
        raw = {route: {key: torch.tensor(values[key]) for key in readers}
               for route, values in record["results"]["input"].items()}
    for route, source in sources.items():
        tracks = defaultdict(lambda: defaultdict(list))
        for start in range(0, len(chips), batch):
            part = slice(start, start+batch)
            clean, x, z = (a[part].to(device) for a in (chips.clean, source, field))
            if is_shared:
                if controls is None:
                    reference = .5*(model.reference(x, z)+model.reference(x, -z))
                else:
                    positive, one = model.observe(x, z)
                    negative, two = model.observe(x, -z)
                    reference = .5*(one+two)
                tracks["reference"]["resnet18"].append(predictions(model.classifier.backbone.fc, reference).cpu())
                base = model.generate(x, z)
                final = model.correct(base, reference)
                if controls is not None:
                    controls.observe(route, clean, x, positive, negative, base, final)
                outputs = {"unguided": base, "final": final}
            elif model is not None:
                final = model(x, noise=z, brownian_entropy=plan["seed"]+start)
                outputs = {"final": final}
            else:
                final = x
                outputs = {"input": x}
            for variant, value in outputs.items():
                if (value.shape != x.shape or not value.isfinite().all() or value.min() < 0 or value.max() > 1):
                    raise ValueError("Unexpected image shape or range")
                track = tracks[variant]
                scores = measures(value, clean)
                scores["change_rmse"] = (value-x).flatten(1).square().mean(1).sqrt()*255
                for key, vector in scores.items():
                    track[key].append(vector.cpu())
                for key, (reader, _) in readers.items():
                    track[key].append(predictions(reader, value).cpu())
            for index in selected:
                if start <= index < start+len(x):
                    examples[route, index] = final[index-start, 0].cpu()
        for variant, records in tracks.items():
            measures_by_route[variant][route] = {key: torch.cat(v) for key, v in records.items()}
        print("validation", name, route, len(chips), round(time.monotonic()-started, 1), "s", flush=True)
    if name == "input":
        raw = measures_by_route["input"]
    totals = summarize(measures_by_route, raw, chips.labels)
    if cfg["profile"] != "smoke" and any(r["change_rmse"] == 0 for r in totals.get("final", {}).values()):
        raise ValueError("Purification did not edit the image")
    compact = {tag: {route: {k: v.tolist() for k, v in records.items()} for route, records in routes.items()}
               for tag, routes in measures_by_route.items()}
    atomic_json(sample_file, dict(ids=chips.ids, labels=chips.labels.tolist(), results=compact))
    panel = torch.cat([torch.cat([examples[route, i] for route in sources], 1) for i in selected])
    Image.fromarray((panel*255).round().byte().numpy()).save(image_file)
    result = dict(protocol=protocol, n=len(chips), labels_sha256=json_hash(chips.labels.tolist()),
                  records=file_hash(sample_file), preview=file_hash(image_file), summary=totals,
                  seconds=round(time.monotonic()-started, 2))
    if controls is not None:
        result["specialists"] = controls.save(folder/"specialists.json", chips)
    atomic_json(target, result)
    return result
