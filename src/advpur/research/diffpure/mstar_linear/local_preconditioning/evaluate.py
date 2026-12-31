"""Frozen readouts on paired outputs. Validation and untouched test cohorts are separate."""
from __future__ import annotations

from collections import defaultdict
import gc
import re
import time
from pathlib import Path

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.evaluation.arithmetic import evaluation_arithmetic
from ...reference_mechanism.image_measures import measures
from .. import readout, resources, sampled, specialist
from ..cross_attack import protocol as cross
from . import controls, fit, moments as mo, protocol as p
from .model import METHODS

SOURCES = ("resnet18", "vgg19", "vit_tiny_patch16")
READERS = ("resnet18", *specialist.DIMS)
ATTACKS = ("pgd_8_255", "fgsm_8_255", "autoattack_8_255")
SAMPLE_ID = "4a4f70c826a6ee279c2bd9fa865f5c5c83d7996fd278aed5ecbef8defe823ae7"
DIRECT = "direct"


def inputs(cfg, data, split):
    if split in ("val", "pilot"):
        chips = data["val"] if split == "val" else p.pilot(data, cfg)
        return chips, {"clean": chips.clean, "resnet18/pgd10": chips.observed}, {}
    if split != "test":
        raise ValueError(split)
    old, archive, previous = cross.cohort(cfg)
    expected = p.read_json(cross.TABLES/"protocol.json")
    excluded = old.ids+previous.ids
    ids = cross.select(archive.ids, archive.labels, list(map(int, archive.evaluation)), excluded,
                       per_class=cfg["local_preconditioning"]["test_per_class"])
    if (json_hash(ids) != SAMPLE_ID or set(excluded) & set(ids)
            or old.ids != expected["ids"] or set(ids) & set(data["train"].ids+data["val"].ids)):
        raise ValueError("Untouched test cohort changed")
    positions = [archive.index[s] for s in ids]
    x = torch.from_numpy(archive.clean[positions])
    labels = torch.as_tensor(archive.labels[positions], dtype=torch.long)
    if not torch.equal(labels, torch.arange(10).repeat(20)):
        raise ValueError("Unexpected class balance")
    chips = resources.Chips(x, labels, ids, dict(dataset_version=resources.VERSION, sample_ids_sha256=SAMPLE_ID))
    groups = {"clean": chips.clean}
    checks = {}
    for source in SOURCES:
        for attack in ATTACKS:
            key = source+"/"+attack
            val, preds, meta = cross.fetch(archive, chips, source, attack, expected["readers"][source])
            if (any(expected["groups"][key][k] != v for k, v in meta.items() if k != "tensors")
                    or (val-x).abs().amax() > 8/255+2.e-6 or not val.isfinite().all()
                    or val.min() < 0 or val.max() > 1):
                raise ValueError("Unregistered attack or input")
            checks[key] = dict(**meta, cache_correct=int((preds == labels).sum()))
            groups[key] = val
    return chips, groups, checks


def networks(cfg, data, device):
    checksums = p.read_json(cross.TABLES/"protocol.json")["readers"]
    nets = {}
    for name in READERS:
        if name == "resnet18":
            net, info = resources.frozen_reader(cfg, data, device)
        else:
            net, info = specialist.classifier_for(name, data["train"].fingerprint, device)
        if info["sha256"] != checksums[name]:
            raise ValueError("Different classification weights")
        nets[name] = net
    return nets


def linear(y, z, process, level, record, clean_input=False):
    """Analytical paired estimate of x, with no neural network."""
    w = record["window"]
    m, s = mo.stats(y, w)
    a = float(process.alphas_cumprod[level-1])
    sigma = 0. if clean_input else .5*(1/a-1)**.5
    k, _ = mo.coefficients(*mo.maps(s, record, "paired"), sigma)
    return (mo.full(m*(1-k), w)+mo.full(k, w)*(y+sigma*z)).clamp(0, 1)


def stats(output, x, y, nets):
    if (output.shape != x.shape or output.dtype != torch.float32 or output.min() < 0
            or output.max() > 1 or not output.isfinite().all()):
        raise ValueError("Output must be a finite single-channel image in [0,1]")
    part = measures(output, x)
    part["change"] = (output-y).square().flatten(1).mean(1).sqrt()*255
    part["mse"] = part["rmse"].square()
    for name, net in nets.items():
        logits = net(output)
        if not logits.isfinite().all():
            raise ValueError(name)
        part[name] = logits.argmax(1)
    return part


def summarize(scores, labels, source):
    correct = {key: scores[key] == labels for key in READERS}
    other = torch.stack([value for key, value in correct.items() if key != source]).double()
    return dict(n=len(labels), **{k: int(v.sum()) for k, v in correct.items()},
                origin=int(correct[source].sum()), others=float(other.mean()),
                all_correct=int(torch.stack(list(correct.values())).all(0).sum()),
                **{key: float(scores[key].double().mean()) for key in scores if key not in READERS})


def purify(net, y, z, level, variant):
    if variant == "raw":
        return y
    if variant in ("linear", "linear_input"):
        return linear(y, z, net.process, level, net.record, clean_input=variant == "linear_input")
    if variant == "swapped":
        return net(y, z, level, swap=True)
    if variant == "shifted":
        return net(y, z, level, shift=net.record["window"]//2)
    if variant.split("_w")[0] != net.method:
        raise ValueError(variant)
    return net(y, z, level)


@torch.no_grad()
def collect(net, inputs, chips, z, nets, device, level, variant, batch, clean_output=None):
    results = defaultdict(list)
    images = []
    for i in range(0, len(chips), batch):
        s = slice(i, i+batch)
        x, y, field = [a[s].to(device) for a in (chips.clean, inputs, z)]
        out = purify(net, y, field, level, variant)
        info = stats(out, x, y, nets)
        if clean_output is not None:
            dx = (clean_output[s].to(device)-x)*255
            dy = (out-clean_output[s].to(device))*255
            delta = (y-x)*255
            info.update(residual=dy.square().flatten(1).mean(1), cross=(2*dx*dy).flatten(1).mean(1),
                        projection=(dy*delta).flatten(1).sum(1)/delta.square().flatten(1).sum(1).clamp_min(1e-12))
        for k, v in info.items():
            results[k].append(v.cpu())
        images.append(out.cpu())
    return dict(scores={k: torch.cat(v) for k, v in results.items()}, output=torch.cat(images))

def persist(out, stamp, net, groups, chips, fields, nets, device, level, variant, batch):
    out.mkdir(parents=True, exist_ok=True)
    path = out/"protocol.json"
    if path.is_file() and p.read_json(path) != stamp:
        raise ValueError(f"Refusing to mix evaluation protocols at {out}")
    atomic_json(path, stamp)
    start = time.monotonic()
    clean_output = None
    clean_mse = None
    summaries = []
    for key, inputs in groups.items():
        target = out/(key.replace("/", "__")+".pt")
        identity = dict(protocol=json_hash(stamp), group=key, input=p.tensor_digest([inputs]))
        if target.with_suffix(".json").exists():
            record = cross.cached(target, identity)
        else:
            record = collect(net, inputs, chips, fields, nets, device, level, variant, batch, clean_output)
            if key != "clean":
                scores = record["scores"]
                torch.testing.assert_close(clean_mse+scores["residual"]+scores["cross"], scores["mse"],
                                           atol=.0005, rtol=1.e-5)
            cross.stamped_save(target, record, identity)
        if key == "clean":
            clean_output, clean_mse = record["output"], record["scores"]["mse"]
        source = key.split("/")[0] if key != "clean" else "resnet18"
        scores = summarize(record["scores"], chips.labels, source)
        if key == "clean":
            scores.update(residual="", cross="", projection="")
        summaries.append(dict(group=key, variant=variant, level=level, seed=stamp["seed"], **scores))
        print(stamp["split"], variant, level, key, scores["origin"], "/", len(chips),
              "RMSE", round(scores["rmse"], 4), "SSIM", round(scores["ssim"], 5),
              round(time.monotonic()-start, 2), "s", flush=True)
    p.save_csv(out/"summary.csv", summaries)


def cache(cfg, split, variant, level, seed):
    return p.folder(cfg)/"eval"/split/f"{variant}_{level}_{seed}"


def read(cfg, split, variant, level, seed, group):
    out = cache(cfg, split, variant, level, seed)
    protocol = p.read_json(out/"protocol.json")
    target = out/(group.replace("/", "__")+".pt")
    rec = cross.cached(target, dict(protocol=json_hash(protocol), group=group, input=protocol["groups"][group]))
    return protocol, rec


@torch.no_grad()
def run(cfg, data, device, split, variants, levels, *, seed=None):
    opts = cfg["local_preconditioning"]
    seed = seed if seed is not None else opts["test_seed" if split == "test" else "validation_seed"]
    chips, groups, archives = inputs(cfg, data, split)
    fields = readout.fields(chips.clean, seed, 48, device)
    nets = networks(cfg, data, device)
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        common = dict(**p.identity(cfg, data), split=split, seed=seed, n=len(chips), ids=chips.ids,
                      labels=chips.labels.tolist(), aliases=archives, fields=p.tensor_digest([fields]),
                      groups={k: p.tensor_digest([v]) for k, v in groups.items()},
                      arithmetic=dict(**policy, attention="math"), batch=opts["eval_batch"],
                      readers=p.read_json(cross.TABLES/"protocol.json")["readers"],
                      code=file_hash(Path(__file__)))
        for variant in variants:
            window_test = re.fullmatch(r"(condition|paired|gaussian)_w(4|16)", variant)
            if window_test:
                method = window_test[1]
            elif variant in ("swapped", "shifted"):
                method = "paired"
            elif variant in ("raw", "linear", "linear_input"):
                method = "direct"
            else:
                method = variant
            loader = controls.load if method in controls.BASELINES else fit.load
            net = loader(cfg, data, method, device)
            if window_test:
                # Inference sensitivity only. The weights were trained on 8x8 windows.
                net.record = mo.fit(data["train"], int(window_test[2]), opts["bins"])
            if variant in ("linear", "linear_input"):
                net.record = mo.fit(data["train"], opts["window"], opts["bins"])
            weights = p.tensor_digest(net.state_dict().values())
            for level in levels:
                if level not in opts["levels"]:
                    raise ValueError("Only prespecified levels allowed")
                out = cache(cfg, split, variant, level, seed)
                stamp = dict(**common, variant=variant, level=level, method=method, weights=weights,
                             statistics=json_hash(net.record))
                persist(out, stamp, net, groups, chips, fields, nets, device, level, variant, opts["eval_batch"])
            del net
            gc.collect()
            torch.cuda.empty_cache()
