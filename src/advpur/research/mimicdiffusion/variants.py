"""Separate equation interpretations, a bicubic control, and a development-only stability audit."""
from __future__ import annotations

from dataclasses import asdict
import torch

from ...common.artifacts import atomic_json
from ...common.data import make_dataset, dataset_fingerprint
from ...common.models.classifier import load_classifier
from . import edm, experiment, resources as r, sampler


def variants(dataset):
    # sum = literal L1 in (11) and (12). spatial = channel sum then each image's spatial mean.
    # Fix all other settings including the complete 100-step DDPM path.
    common = dict(first=50, last=80, interpolation="bicubic")
    fixed = dict(reference_batch=16, rho=3000.0)
    return {
        "sum": sampler.Guidance(**common, rule="sum"),
        "spatial": sampler.Guidance(**common, rule="spatial"),
        "cubic": sampler.Guidance(**fixed, interpolation="bicubic"),
        "window": sampler.Guidance(**fixed, **common),
    }


def controls(dataset):
    # Same released algorithm, change only one factor at a time.
    methods = variants(dataset)
    return {"vp_cubic": methods["cubic"], "vp_window": methods["window"]}


def equation_methods(dataset):
    names = variants(dataset)
    group = {k: names[k] for k in ("spatial", "sum")}
    if dataset == "cifar10":
        group["edm_public"] = sampler.Guidance()
    return group


def protocol_extra(dataset, metadata):
    return dict(network=metadata, mode="VP state, EDM denoiser" if dataset == "cifar10" else "native VP",
                edm_code=r.rgb.code(edm.__file__) if dataset == "cifar10" else None)


def equations(dataset, device):
    check = r.sar.read_json(r.DOC / dataset / "stability.json")
    net, info = network(dataset, device)
    study = r.load(dataset, device)
    if (info != check["prior"] or set(check["ids"]) & set(study.ids)
            or check["protocol"] != "clean_validation_only"):
        raise ValueError("Prior or development set changed")
    for name, spec in equation_methods(dataset).items():
        if name in check["rows"] and asdict(spec) != check["rows"][name]["spec"]:
            raise ValueError("Development and test recipes differ")
        experiment.run(study, net, None, info["sha256"], {name: spec}, device,
                       edm=dataset == "cifar10", extra=protocol_extra(dataset, info))


def development(dataset, device):
    cfg = r.configuration(dataset)
    samples = make_dataset(cfg, "val", full=True)
    fp = dataset_fingerprint(samples)
    if fp["manifest_sha256"] != cfg["resources"]["manifest_sha256"] or fp["split"] != "val":
        raise ValueError("Need the registered clean development split")
    spec = cfg["classifier"]
    reader, info = load_classifier(spec["checkpoint"], device, fp["classes"], expected_data=fp, settings=spec)
    if info["sha256"] != cfg["resources"]["classifier_sha256"]:
        raise ValueError("Wrong development classifier")
    by_class = [[] for _ in range(10)]
    for j, record in enumerate(samples.records):
        y = samples.class_to_idx[record["class"]]
        by_class[y].append(j)
    selected = [row[i] for i in (0, 1) for row in by_class]
    xs, ys, ids = zip(*(samples[j] for j in selected))
    if not all(v.startswith("val/") for v in ids) or list(ys) != list(range(10))*2:
        raise ValueError("Unexpected order for clean validation")
    return torch.stack(xs).to(device), torch.tensor(ys, device=device), list(ids), reader


def network(dataset, device):
    if dataset == "cifar10":
        return edm.load(device)
    net, _, sha = r.prior("mstar", device)
    return net, {"sha256": sha, "architecture": "native-U-Net", "parameters": sum(v.numel() for v in net.parameters())}


@torch.no_grad()
def audit(dataset, device):
    x, labels, ids, reader = development(dataset, device)
    net, info = network(dataset, device)
    shape = x.shape
    results = {}
    for name, spec in variants(dataset).items():
        if name not in ("sum", "spatial"):
            continue
        model = sampler.MimicDiffusion(net, shape[-1], shape[1], spec, edm=dataset == "cifar10")
        trace, images = [], []
        for k, batch in enumerate(x.split(4)):
            steps = []
            output = model(batch, seed=710 + k, raw=True, callback=experiment.observe(batch, batch, steps))
            images.append(output)
            trace.append(torch.stack(steps, 1))
        trajectory = torch.cat(trace)
        raw = torch.cat(images)
        if not (torch.isfinite(trajectory).all() and torch.isfinite(raw).all()):
            raise ValueError("Nonfinite development images or states")
        clamped = raw.clamp(0, 1)
        clip = (raw != clamped).float().flatten(1).mean(1)
        row = dict(spec=asdict(spec), n=len(x), correct=int((reader(clamped).argmax(1) == labels).sum()),
                   clip=float(clip.mean()), lo=float(raw.amin()), hi=float(raw.amax()),
                   rmse=float((clamped-x).square().flatten(1).mean(1).sqrt().mean()*255),
                   peak_state_rms=float(trajectory[..., -1].max()),
                   peak_shift_rms=float(trajectory[..., -2].max()),
                   trace=trajectory.double().mean(0).tolist())
        results[name] = row
        print("validation", dataset, name, {k:v for k,v in row.items() if k != "trace"}, flush=True)
    record = dict(protocol="clean_validation_only", ids=ids, labels=labels.tolist(),
                  clean_correct=int((reader(x).argmax(1) == labels).sum()), prior=info, rows=results,
                  steps=list(experiment.MONITOR), fields=list(experiment.TRACE_KEYS))
    atomic_json(r.DOC / dataset / "stability.json", record)
    return record
