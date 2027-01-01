"""Prospective, balanced fixed-attack comparison. No original in the calibration set."""

import hashlib

import torch

from ....common.artifacts import atomic_json, file_hash, json_hash
from ....common.data import make_dataset
from ....common.evaluation.mstar_linear_cache import LinearArchive, SUMS
from ..mstar_linear import sampled, specialist
from . import protocol as p

DOC = p.DOC / "comparison"
ARCHIVE = p.DOC.parent / "paired_displacement/mechanism/185010.json"
READERS = ("resnet18", "vit_tiny_patch16", "mobilenet_v1", "vgg19")
ATTACKS = ("pgd", "fgsm", "autoattack")
SALT = "linear-mstar-sar-residual/v1/"


def select(ids, labels, pool, blocked, per_class=20):
    if len(set(ids)) != len(ids) or len(labels) != len(ids) or not blocked.issubset({ids[i] for i in pool}):
        raise ValueError("Unexpected evaluation sample map")
    if len(pool) != len(set(pool)) or per_class < 1:
        raise ValueError("Duplicate eligible samples or invalid group size")
    groups = [[] for _ in range(10)]
    for i in pool:
        groups[int(labels[i])].append(ids[i])
    if min(map(len, groups)) < per_class:
        raise ValueError("Insufficient eligible originals")
    for group in groups:
        group.sort(key=lambda sid: (sid in blocked, hashlib.sha256((SALT + sid).encode()).digest()))
    return [group[i] for i in range(per_class) for group in groups]


def routes():
    return ["clean", *(f"{src}/{key}_{budget}_255" for budget in (8, 4) for src in READERS for key in ATTACKS)]


def register(path, data):
    if path.exists():
        if p.read(path) != data:
            raise ValueError(f"Frozen protocol changed at {path.name}")
    else:
        atomic_json(path, data)


def cohort(cfg, plan):
    test = make_dataset(cfg, "test", full=True)
    ar = LinearArchive(cfg["paths"]["mstar_linear_adv"], test)
    past = p.read(ARCHIVE)
    prior = set(past["inputs"]["excluded"]) | set(past["ids"])
    if len(prior) != 1600 or past["inputs"]["manifest"] != p.resources.MANIFEST:
        raise ValueError("Historical IDs or version changed")
    ids = select(ar.ids, ar.labels, ar.evaluation, prior)
    positions = [ar.index[s] for s in ids]
    labels = torch.as_tensor(ar.labels[positions], dtype=torch.long)
    if not torch.equal(labels, torch.arange(10).repeat(20)) or len(set(ids) - prior) != 120:
        raise ValueError("Unexpected ten-class or prior-exposure counts")
    index = {r["output"]: i for i, r in enumerate(test.records)}
    x, y, order = zip(*(test[index[s]] for s in ids))
    chips = p.resources.Chips(torch.stack(x), labels, ids, {})
    if (list(order) != ids or not torch.equal(chips.clean, torch.from_numpy(ar.clean[positions]))
            or not torch.equal(torch.as_tensor(y), labels)):
        raise ValueError("Misaligned clean inputs")
    seed = plan["fields"]["test"]
    z = p.noise(chips, seed)
    hashes = {k: p.resources.READER if k == "resnet18"
              else specialist.classifier_settings(k)["sha256"] for k in READERS}
    record = dict(scope="linear_amplitude_MSTAR_fixed_classifier_attacks",
                  dataset=p.resources.VERSION, manifest=p.resources.MANIFEST, archive=SUMS,
                  pool=len(ar.evaluation), previous=len(prior), prior_sha256=json_hash(sorted(prior)),
                  previous_file_sha256=file_hash(ARCHIVE), salt=SALT, ids=ids, labels=labels.tolist(),
                  classes=list(test.classes), previously_used=[s in prior for s in ids],
                  clean=p.resources.tensor_digest([chips.clean, labels]), readers=hashes,
                  routes=routes(), seed=seed, field_sha256=p.resources.tensor_digest([z]),
                  arithmetic="strict_fp32", batch=plan["batch_generate"], thresholds=plan["thresholds"],
                  bootstrap_seed=plan["bootstrap_seed"], bootstrap_draws=10000)
    register(DOC / "cohort.json", record)
    return chips, z, ar, record


def attacked(chips, ar, record, route):
    src, condition = route.split("/")
    name, budget, unit = condition.split("_")
    x, pred, meta = sampled.fetch(ar, chips, src, record["readers"][src], condition)
    cfg = meta["attack"]
    if (unit != "255" or int(budget) not in (4, 8) or name not in ATTACKS
            or cfg["name"] != name or cfg["norm"] != "Linf"
            or abs(cfg["epsilon"] - int(budget) / 255) > 1e-8
            or (name == "pgd" and (cfg["steps"] != 20 or not cfg["random_start"]))):
        raise ValueError("Unexpected fixed attack settings")
    return x, pred.long(), dict(meta, source_sha256=record["readers"][src],
                                images=p.resources.tensor_digest([x]))


def audit(cfg, plan):
    chips, _, ar, record = cohort(cfg, plan)
    print("registered balanced original IDs", json_hash(chips.ids), flush=True)
    sources = {}
    for route in routes()[1:]:
        _, _, sources[route] = attacked(chips, ar, record, route)
    register(DOC / "attacks.json", sources)
    print("verified frozen cache and source bindings", len(sources), flush=True)
