"""Only cached, version-checked observations. No attacks or parameter updates."""

from pathlib import Path

import torch

from ....common.artifacts import file_hash
from ....common.config import ROOT, resolve_path
from ..mstar_linear import inference, resources, readout, validation
from ..mstar_linear.cross_attack import protocol as mp, engine
from ..mstar_linear.spatial import protocol as sp
from ..cifar10_readout import protocol as cp, prior, inputs
from ..cifar10_readout.levels import evaluate as ev, fit
from ..reference_mechanism import image_measures

DOC = ROOT / "docs/research/diffpure/paired_displacement"
TEMP = ROOT / "tmp/paired_displacement"


def prepare(dataset, device, dev=False):
    if dataset == "mstar":
        cfg = resources.configuration()
        rec = resources.read_json(inference.RECORDS / "training.json")["stages"]["shared"]
        path = resolve_path(rec["path"])
        if file_hash(path) != rec["sha256"] or rec["step"] != 25000:
            raise ValueError("Wrong diffusion weights")
        settings = dict(cfg, diffusion=dict(cfg["diffusion"], checkpoint=str(path)))
        net, proc, _ = validation.load_diffusion(settings, device)
        spec = cfg["classifier"]
        train = resources.read_json(inference.RECORDS / "classifiers.json")["splits"]["train"]
        reader, info = resources.load_classifier(
            spec["checkpoint"], device, train["classes"], expected_data=train, settings=spec
        )
        if info["sha256"] != resources.READER:
            raise ValueError("Unexpected reader")
        return (
            cfg,
            lambda level: readout.sampler(net, proc, cfg, level),
            reader,
            dict(weights=rec["sha256"], reader=info["sha256"]),
        )
    if dataset != "cifar10":
        raise ValueError("Unknown dataset")
    cfg = fit.config()
    net, info = cp.classifier(cfg, cp.samples(cfg, "test"), device)
    master, meta = prior.load_prior(cfg, None, "mirror", device)
    return (
        cfg,
        lambda level: readout.sampler(
            master.model, master.process, {"diffusion": {"model": meta["model"]}}, level
        ),
        net,
        dict(weights=meta["sha256"], reader=info["sha256"]),
    )


def development(dataset, cfg):
    if dataset == "mstar":
        parts, meta = sp.development(cfg)
        part = parts["dev"]
        return part.clean[:60], part.observed[:60], part.labels[:60], part.ids[:60]
    folder = cp.output(cfg) / "inputs"
    audit = cp.read(folder / "inputs.json")
    train = cp.samples(cfg, "train")
    if (
        audit["identity"]["train"] != train.stamp()
        or file_hash(folder / "inputs.pt") != cfg["cifar_levels"]["cached_sha256"]
    ):
        raise ValueError("Unexpected CIFAR training inputs")
    values = torch.load(folder / "inputs.pt", map_location="cpu", weights_only=True)["train10"]
    if (
        inputs.check(values, train.clean[: len(values)])["sha256"]
        != audit["records"]["train10"]["sha256"]
    ):
        raise ValueError("Bad CIFAR training pairs")
    return train.clean[:60], values[:60], train.labels[:60], train.ids[:60]


def quality(dataset, y, x):
    return image_measures.measures(y, x) if dataset == "mstar" else ev.m.rgb_metrics(y, x)


def take_mstar(cfg, confirm=False):
    """Skip the four previously inspected 200-chip cohorts, in their original order."""
    test, archive, original = mp.cohort(cfg)
    blocked = original.ids + test.ids
    for _ in range(4 if confirm else 3):
        ids = mp.select(archive.ids, archive.labels, list(map(int, archive.evaluation)), blocked)
        if set(ids) & set(blocked):
            raise ValueError("Reused cohort")
        blocked.extend(ids)
    idx = [archive.index[k] for k in ids]
    labels = torch.as_tensor(archive.labels[idx], dtype=torch.long)
    part = resources.Chips(torch.from_numpy(archive.clean[idx]), labels, ids, test.fingerprint)
    identity = cp.read(mp.TABLES / "protocol.json")
    data = {"clean": part.clean}
    attacks = {}
    for source in (mp.READERS[0], mp.READERS[-1]):
        for attack in (cp.PRIMARY if confirm else (*cp.PRIMARY, "cw")):
            x, _, meta = mp.fetch(archive, part, source, attack, identity["readers"][source])
            key = source + "/" + attack
            data[key] = x
            attacks[key] = meta
    return (
        part,
        data,
        dict(
            dataset=resources.VERSION,
            excluded=blocked[:-200],
            attacks=attacks,
            readers=identity["readers"],
            manifest=resources.MANIFEST,
        ),
    )


def take_cifar(cfg, net, device, start):
    test = cp.samples(cfg, "test")
    if not start:
        data, _ = ev.fixed_inputs(cfg, net, test, device)
        return (
            test,
            data,
            dict(dataset="cifar10_official_v1", attack_pack=cfg["cifar_levels"]["cached_sha256"]),
        )
    full = cp.samples(dict(cfg, cifar_readout=dict(cfg["cifar_readout"], test_count=start + 200)), "test")
    if set(full.digests[:start]) & set(full.digests[start:]):
        raise ValueError("Repeated CIFAR images")
    test = cp.Samples(
        full.clean[start:],
        full.labels[start:],
        full.ids[start:],
        full.indices[start:],
        full.fingerprint,
        full.digests[start:],
    )
    values, old, recipe = inputs.archived(cfg, test)
    data = dict(clean=test.clean, **values)
    for k, v in data.items():
        pred = torch.cat([net(x.to(device)).argmax(1).cpu() for x in v.split(100)])
        if not torch.equal(pred, old[k]):
            raise ValueError("Archived scores changed")
    return test, data, dict(dataset="cifar10_official_v1", excluded=full.ids[:start], recipe=recipe)
