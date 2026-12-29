"""Select an untouched-by-the-prior-sample cohort; bind each float32 image to its original."""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.config import resolve_path
from .. import cross_read as cr, first_geometry as fg, inference, readout, resources, sampled
from ..resources import read_json, tensor_digest
from ..spatial import protocol as spatial

SALT = "mstar-linear/cross-attack/v1/"
TEST_SEED = 101010
SECOND_SEED = 106010
ALT_SEED = 111010
DOC = inference.RECORDS.parent/"cross_attack"
TABLES = DOC/"results"
OUT = "cross_attack_v1"
BATCH = 10
READERS = cr.READERS
ATTACKS = sampled.ATTACKS
SAVE = spatial.save_csv


def folder(cfg):
    return resolve_path(cfg["linear_retraining"]["output"])/OUT


def select(ids, labels, keep, excluded, per_class=20):
    if len(ids) != len(set(ids)) or len(labels) != len(ids) or len(set(keep)) != len(keep) or per_class < 1:
        raise ValueError("Invalid archive indices")
    blocked = set(excluded)
    by_label = [[] for _ in range(10)]
    for index in keep:
        if not 0 <= index < len(ids) or not 0 <= labels[index] < 10:
            raise ValueError("Out-of-range sample")
        if ids[index] not in blocked:
            by_label[int(labels[index])].append(ids[index])
    for part in by_label:
        if len(part) < per_class:
            raise ValueError("Insufficient disjoint test chips")
        part.sort(key=lambda x: hashlib.sha256((SALT+x).encode("utf-8")).digest())
    return [part[j] for j in range(per_class) for part in by_label]


def training(cfg):
    splits, identity = spatial.development(cfg)
    train = splits["train"]
    all_train = resources.read_chips(cfg)["train"]
    # Also exclude the 100 calibration chips used by the pre-existing spatial update.
    seen = set(train.ids+splits["cal"].ids)
    blocked = torch.tensor([j for j, sid in enumerate(all_train.ids) if sid in seen])
    idx = spatial.sample(all_train.labels, ALT_SEED, per_class=50, exclude=blocked)
    alt = resources.Chips(all_train.clean[idx], all_train.labels[idx], [all_train.ids[i] for i in idx], all_train.fingerprint)
    if len(seen) != 600 or set(alt.ids) & seen or len(alt) != len(train) or len(train) != 500:
        raise ValueError("Alternate clean training set overlaps")
    return train, alt, identity


def cohort(cfg):
    prior, archive = sampled.cohort(cfg)
    original = read_json(inference.RECORDS/"first_geometry/protocol.json")["protocol"]
    if original["test_ids"] != json_hash(prior.ids):
        raise ValueError("Earlier IDs changed")
    ids = select(archive.ids, archive.labels, list(map(int, archive.evaluation)), prior.ids)
    positions = [archive.index[i] for i in ids]
    images = torch.from_numpy(archive.clean[positions])
    y = torch.as_tensor(archive.labels[positions], dtype=torch.long)
    if not torch.equal(y, torch.arange(10).repeat(20)) or set(ids) & set(prior.ids):
        raise ValueError("Sample ordering error")
    test = resources.Chips(images, y, ids, prior.fingerprint)
    return test, archive, prior


def fetch(archive, test, source, attack, classifier):
    x, cached, meta = sampled.fetch(archive, test, source, classifier, attack)
    spec = meta["attack"]
    if attack not in ATTACKS or spec["name"] != attack.split("_")[0]:
        raise ValueError("Unexpected archive route")
    if (attack in ("cw", "deepfool")) != (spec["norm"] == "L2"):
        raise ValueError("Mismatched norm family")
    if spec["norm"] != "L2" and (spec["norm"] != "Linf" or abs(spec["epsilon"]-8/255) > 1.e-8):
        raise ValueError("Wrong Linf radius")
    if attack == sampled.PGD and (spec["steps"] != 20 or not spec["random_start"]):
        raise ValueError("Wrong PGD condition")
    return x, cached.long(), dict(**meta, reader=classifier, tensors=tensor_digest([x]))


def inspect(cfg):
    train, alt, ident = training(cfg)
    test, archive, prior = cohort(cfg)
    report = read_json(inference.RECORDS/"training.json")
    readers = read_json(inference.RECORDS/"vgg_vit200.json")["protocol"]["classifiers"]
    ensure = read_json(inference.RECORDS/"classifiers.json")["readers"]
    if (len(set(train.ids+alt.ids+test.ids)) != 1200 or set(readers) != set(READERS)
            or any(readers[r] != ensure[r]["sha256"] for r in READERS)
            or any(readers[r] != sha for r, sha in report["classifiers"].items())):
        raise ValueError("Missing verified model or repeated example")
    route_meta, previous, levels = {}, {}, {}
    for attack in ATTACKS:
        for key in READERS:
            x, cache, meta = fetch(archive, test, key, attack, readers[key])
            if levels.setdefault(attack, meta["attack"]) != meta["attack"]:
                raise ValueError("Different attack settings by classifier")
            delta = (x-test.clean).flatten(1)
            norm = delta.norm(dim=1)
            info = dict(zero=int((norm == 0).sum()), mean_l2=float(norm.double().mean()),
                        mean_linf=float(delta.abs().amax(1).double().mean()), cached_correct=int((cache==test.labels).sum()))
            route_meta[key+"/"+attack] = dict(**meta, **info)
        print("verified", attack, len(READERS), "sources", flush=True)
    old = read_json(inference.RECORDS/"first_geometry/protocol.json")
    for name in ("shared", "direct75_120", "direct75_20"):
        stage = report["stages"][name]
        if stage["sha256"] != file_hash(resolve_path(stage["path"])):
            raise ValueError("Wrong restoration weights")
        previous[name] = stage["sha256"]
    if (previous["shared"] != ident["model"] or ident["pairs"] != old["protocol"]["paired_train"]
            or old["protocol"]["train_ids"] != json_hash(train.ids)):
        raise ValueError("Unregistered calibration")
    record = dict(scope="fixed_classifier_attacks_linear_MSTAR", dataset=resources.VERSION,
                  manifest=resources.MANIFEST, checksums=sampled.SUMS, n=len(test), classes=train.fingerprint["classes"],
                  salt=SALT, excluded_sample=json_hash(prior.ids), evaluation_pool=len(archive.evaluation),
                  ids=test.ids, test_ids=json_hash(test.ids), clean=tensor_digest([test.clean, test.labels]),
                  train=ident, training_ids=json_hash(train.ids), alt_ids=json_hash(alt.ids),
                  alt_clean=tensor_digest([alt.clean, alt.labels]), fields=dict(train=fg.TRAIN_SEED, test=TEST_SEED,
                  independent=SECOND_SEED, alternative=ALT_SEED), field_batch=48, batch=BATCH, readers=readers,
                  attacks=list(ATTACKS), groups=route_meta, weights=previous,
                  spatial={k: v["sha256"] for k,v in read_json(spatial.RESULTS/"training.json")["groups"].items()},
                  model_readouts={k: report["readouts"][k]["sha256"] for k in previous},
                  code=spatial.source_hashes(__file__, sampled.__file__, resources.__file__))
    dest = TABLES/"protocol.json"
    if dest.is_file() and read_json(dest) != record:
        raise ValueError("Protocol changed. Check identity before continuing.")
    if not dest.exists():
        atomic_json(dest, record)
    print("input IDs verified", record["test_ids"], "disjoint previous", len(prior))
    return record


def load(cfg):
    identity = read_json(TABLES/"protocol.json")
    train, alt, train_identity = training(cfg)
    test, archive, prior = cohort(cfg)
    if (identity["test_ids"] != json_hash(test.ids) or identity["ids"] != test.ids
            or identity["train"] != train_identity or identity["training_ids"] != json_hash(train.ids)
            or identity["alt_ids"] != json_hash(alt.ids) or identity["clean"] != tensor_digest([test.clean,test.labels])
            or identity["alt_clean"] != tensor_digest([alt.clean, alt.labels])
            or identity["code"] != spatial.source_hashes(__file__, sampled.__file__, resources.__file__)):
        raise ValueError("Configuration or input mismatch")
    return dict(cfg=cfg, identity=identity, test=test, train=train, alt=alt, archive=archive, prior=prior)


def examples(bundle, source, attack):
    key = source+"/"+attack
    meta = bundle["identity"]["groups"][key]
    values, archived, check = fetch(bundle["archive"], bundle["test"], source, attack,
                                    bundle["identity"]["readers"][source])
    if any(meta[k] != v for k,v in check.items()):
        raise ValueError("Cached test route changed")
    return values, archived


def field(images, seed, device):
    return readout.fields(images, seed, 48, device)


def batches(images):
    for i in range(0, len(images), BATCH):
        yield slice(i, i+BATCH)


def stamped_save(path: Path, payload, identity):
    sha = resources.save_tensor(path, payload)
    atomic_json(path.with_suffix(".json"), dict(identity=identity, sha256=sha))


def cached(path: Path, identity):
    record = read_json(path.with_suffix(".json"))
    if record["identity"] != identity or record["sha256"] != file_hash(path):
        raise ValueError(f"Obsolete results for {path.name}")
    return torch.load(path, weights_only=True, map_location="cpu")
