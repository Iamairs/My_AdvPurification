"""Sensitivity to the size and choice of the clean set used by each ridge probe."""
from __future__ import annotations

import gc

import torch

from ....common.artifacts import json_hash
from ....common.data import make_dataset
from ..mstar_linear import readout
from ..mstar_linear.resources import tensor_digest
from . import evaluate as ev, inputs, measure as m, observation as obs, prior, protocol as p

STAGES = ("raw", "matched100", "first", "train_zero")
SPLITS = ("main500", "all2334", "other500")
ROUTES = ("clean", *p.PRIMARY)


def alternative(cfg, train, test):
    if train.fingerprint["split"] != "train" or test.fingerprint["split"] != "test":
        raise ValueError("Unverified training and test cohorts")
    ds = make_dataset(cfg, "train", full=True)
    blocked = set(train.digests+test.digests)
    valid = [i for i,r in enumerate(ds.records) if r["sha256"] not in blocked]
    ids = [ds.records[i]["output"] for i in valid]
    labels = [ds.class_to_idx[ds.records[i]["class"]] for i in valid]
    order = [valid[k] for k in p.select(ids, labels, 500, cfg["cifar_readout"]["salt"])]
    images, y, names = zip(*(ds[i] for i in order), strict=True)
    if (set(names) & set(test.ids+train.ids) or any(not name.startswith("train/") for name in names)
            or not torch.equal(torch.tensor(y), torch.arange(500)%10)):
        raise ValueError("Overlapping cohorts or unbalanced alternate sample")
    return p.Samples(torch.stack(images), torch.tensor(y), list(names), order, train.fingerprint,
                     [ds.records[i]["sha256"] for i in order])


@torch.no_grad()
def features(pur, net, x, field, calibration, batch, device):
    """Re-evaluate just the prespecified observations, without another DDIM chain."""
    if x.shape != field.shape:
        raise ValueError("Unpaired draw")
    blocks = {k: [] for k in STAGES}
    a, b = calibration["low"], calibration["root"]/calibration["high"]
    for s in obs.slices(len(x), batch):
        v, z = x[s].to(device), field[s].to(device)
        pre = obs.estimate(pur, v, z, 100, 180)[0]
        matched = obs.estimate(pur, v, z, 100, 100)[0]
        zero = torch.lerp(v+a*z, pre, b)
        for k, img in zip(STAGES, (v, matched, pre, zero), strict=True):
            blocks[k].append(m.e.descriptor(net, "resnet18", img.clamp(0, 1))[0].cpu())
    return {k: torch.cat(v) for k,v in blocks.items()}


def train_heads(feats, labels):
    if (labels.shape != (2834,) or set(feats) != set(STAGES)
            or not torch.equal(labels[:2334], torch.arange(2334)%10)
            or not torch.equal(labels[2334:], torch.arange(500)%10)):
        raise ValueError("Incorrect probe training selection")
    heads = {}
    for name, s in zip(SPLITS, (slice(500), slice(2334), slice(2334, 2834)), strict=True):
        heads[name] = {k: m.pr.ridge(v[s], labels[s]) for k,v in feats.items()}
    return heads


@torch.no_grad()
def run(cfg, device, policy):
    root = p.output(cfg)
    train, test = (p.samples(cfg, key) for key in ("train", "test"))
    net, info = p.classifier(cfg, train, device)
    other = alternative(cfg, train, test)
    fixed, verified = inputs.prepare(cfg, train, test, net, device, policy)
    manifest = p.read(root/"manifest.json")
    if manifest != ev.stamp(cfg, train, test, verified, info, policy, device):
        raise ValueError("Cannot pair main and supplementary observations")
    settings = cfg["cifar_readout"]
    z = ev.fields(settings, train, test, device)
    batch = settings["batch"]
    tail = readout.fields(train.clean[500:], 551010, settings["field_batch"], device)
    x = torch.cat((train.clean, other.clean))
    field = torch.cat((z["fit"], tail, z["fit"]))
    identity = dict(manifest=json_hash(manifest), alternate=other.stamp(), field=tensor_digest([field]),
                    seed=551010, stages=list(STAGES), cohorts=list(SPLITS), code=p.code(__file__))
    result = {}
    for name in prior.NAMES:
        folder = root/name
        recorded = ev.recover(folder, "identity", manifest)
        pur, meta = prior.load_prior(cfg, train, name, device)
        if (recorded["reader"]["identity"]["prior"] != meta
                or p.read(folder/"done.json")["stamp"] != json_hash(recorded)):
            raise ValueError("Wrong diffusion weights or incomplete scoring")
        calibration = recorded["calibration"]
        train_features = features(pur, net, x, field, calibration, batch, device)
        heads = train_heads(train_features, torch.cat((train.labels, other.labels)))
        stamps = {tag: {k: tensor_digest(head) for k,head in d.items()} for tag,d in heads.items()}
        for k,v in stamps["main500"].items():
            if v != recorded["heads"][k]:
                raise ValueError("Cannot reproduce the primary ridge fit for "+k)
        rows = {}
        for route in ROUTES:
            images = test.clean if route == "clean" else fixed[route]
            h = features(pur, net, images, z["test"], calibration, batch, device)
            primary = ev.recover(folder, route, recorded)["predictions"]
            pred = {tag: {k: m.pr.encode(m.pr.fg.scores(head, h[k]).argmax(1)) for k,head in d.items()}
                    for tag,d in heads.items()}
            if any(primary[k]["probe"] != code for k,code in pred["main500"].items()):
                raise ValueError("Primary decisions changed")
            rows[route] = pred
            print(name, route, "strong", {k: int((m.pr.decode(d["first"]) == test.labels).sum())
                                       for k,d in pred.items()}, flush=True)
        result[name] = dict(heads=stamps, predictions=rows)
        del pur, train_features
        gc.collect()
        torch.cuda.empty_cache()
    ev.record(root, "sensitivity", manifest, dict(identity=identity, records=result))
