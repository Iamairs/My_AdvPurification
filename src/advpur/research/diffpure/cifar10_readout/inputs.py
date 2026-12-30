"""Fixed CIFAR image perturbations. Only the released, deterministic classifier is consulted."""
from __future__ import annotations

import random

import numpy as np
import torch
import yaml

from ....common.artifacts import atomic_json, file_hash, json_hash
from ....common.attacks import pgd
from ....common.attacks.autoattack import autoattack
from ....common.config import ROOT, resolve_path
from ..mstar_linear.resources import save_tensor, tensor_digest
from . import protocol as p


def check(x, clean):
    if (x.shape != clean.shape or x.dtype != torch.float32 or not x.isfinite().all()
            or x.min() < 0 or x.max() > 1 or (x-clean).abs().max() > p.LIMIT+2.e-6):
        raise ValueError("Invalid fixed RGB images")
    difference = (x-clean).flatten(1).double()
    return dict(sha256=tensor_digest([x]), n=len(x), zero=int((difference.norm(dim=1) == 0).sum()),
                max_linf=float(difference.abs().max()), mean_l2=float(difference.norm(dim=1).mean()))


def portable(fp):
    return {k: v for k, v in fp.items() if k != "root"}


def archived(cfg, test):
    folder = resolve_path(cfg["cifar_readout"]["cached_pgd"])
    meta = p.read(folder/"metadata.json")
    audit = p.read(folder/"metrics/saved_attack_audit.json")
    old = yaml.safe_load((folder/"config.resolved.yaml").read_text(encoding="utf-8-sig"))
    reader = cfg["classifier"]["sha256"]
    if (meta["status"] != "completed" or old["method"] != "shared"
            or meta["artifacts"]["models"]["classifier"]["sha256"] != reader
            or not audit["complete_experiment_audited"] or audit["classifier_sha256"] != reader
            or audit["count"] != 10000 or portable(test.fingerprint) != portable(meta["artifacts"]["data"])):
        raise ValueError("Unverified PGD archive")
    settings = {d["name"]: d for d in old["attacks"]}
    batch = old["evaluation"]["batch_size"]
    expected = dict(algorithm="pgd", gradient="exact", norm="linf", epsilon=p.LIMIT,
                    step_size=2/255, steps=100, random_start=True, restarts=2, eot=1)
    for name, loss in zip(p.CACHED, ("ce", "margin"), strict=True):
        if settings[name]["loss"] != loss or any(settings[name][k] != v for k, v in expected.items()):
            raise ValueError("Wrong archived baseline")
    data = {name: torch.empty_like(test.clean) for name in p.CACHED}
    predictions = {name: torch.empty_like(test.labels) for name in ("clean", *p.CACHED)}
    seen = set()
    for b in sorted(set(i//batch for i in test.indices)):
        filename = f"{b:07d}.pt"
        journal = torch.load(folder/"metrics/batches"/filename, weights_only=True, map_location="cpu")
        if journal["batch"] != b:
            raise ValueError("Wrong journal row")
        pairs = [(k, i % batch) for k, i in enumerate(test.indices) if i//batch == b]
        for k, j in pairs:
            row = journal["rows"][j]
            if row["sample_id"] != test.ids[k] or row["label"] != int(test.labels[k]) or k in seen:
                raise ValueError("Unpaired journal")
            seen.add(k)
            for name in predictions:
                predictions[name][k] = row[name+"_prediction"]
        for name in p.CACHED:
            record = torch.load(folder/"adversarial"/name/filename, weights_only=True, map_location="cpu")
            if (portable(record["data_fingerprint"]) != portable(test.fingerprint)
                    or record["threat"] != settings[name] or record["images"].dtype != torch.float32):
                raise ValueError("Wrong PGD input identity")
            for k, j in pairs:
                if record["sample_ids"][j] != test.ids[k] or record["labels"][j] != test.labels[k]:
                    raise ValueError("PGD ID mismatch")
                data[name][k] = record["images"][j]
    if len(seen) != len(test):
        raise ValueError("Missing archived IDs")
    for x in data.values():
        check(x, test.clean)
    return data, predictions, settings


def recipe(steps):
    return dict(algorithm="pgd", norm="linf", epsilon=p.LIMIT, step_size=2/255, steps=steps,
                eot=1, restarts=1, random_start=True, loss="ce", target="frozen_classifier",
                selection="best_error_then_loss")


def fixed(net, samples, name, batch, seed, device, n):
    """No purifier, probes or test-time correction in this stage."""
    if samples.fingerprint["split"] != ("train" if name == "train10" else "test"):
        raise ValueError("Input split mismatch")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    outputs = []
    extra = {}
    for start in range(0, n, batch):
        end = min(n, start+batch)
        x = samples.clean[start:end].to(device)
        y = samples.labels[start:end].to(device)
        if name in ("train10", p.PRIMARY[0]):
            meta = recipe(10 if name == "train10" else 20)
            out = pgd.pgd_eot(net, x, y, meta)
        elif name == p.PRIMARY[1]:
            leaf = x.detach().requires_grad_()
            g, = torch.autograd.grad(torch.nn.functional.cross_entropy(net(leaf), y, reduction="sum"), leaf)
            out = (x + p.LIMIT*g.sign()).clamp(0, 1)
            meta = dict(algorithm="fgsm", norm="linf", epsilon=p.LIMIT, loss="ce", steps=1)
        elif name == p.PRIMARY[2]:
            spec = dict(norm="linf", epsilon=p.LIMIT, version="standard")
            out, meta = autoattack(net, x, y, spec, profile="benchmark", seed=42)
            extra = dict(aa_seed=42, version="standard")
        else:
            raise ValueError("Unknown input condition")
        outputs.append(out.detach().cpu())
    return torch.cat(outputs), dict(meta, seed=seed, batch=batch, **extra)


@torch.no_grad()
def replay(net, images, labels, device, batch):
    preds = torch.cat([net(x.to(device)).argmax(1).cpu() for x in images.split(batch)])
    return "".join(map(str, preds.tolist())), int((preds == labels).sum())


def prepare(cfg, train, test, net, device, policy):
    plan = cfg["cifar_readout"]
    if set(train.digests) & set(test.digests):
        raise ValueError("Exact duplicates across the selected splits")
    root = p.output(cfg)/"inputs"
    path, index = root/"inputs.pt", root/"inputs.json"
    n = plan["probe_count"]
    archive, old, settings = archived(cfg, test)
    app = ROOT/"third_party/shared/autoattack/autoattack"
    identity = dict(train=train.stamp(), test=test.stamp(), reader=cfg["classifier"]["sha256"],
                    archive={k: tensor_digest([v]) for k, v in archive.items()},
                    seed=plan["attack_seed"], batch=plan["attack_batch"], n=n, arithmetic=policy,
                    code=p.code(__file__, p.__file__, pgd.__file__, ROOT/"src/advpur/common/attacks/autoattack.py"),
                    aa_code=p.code(*sorted(app.glob("*.py"))), torch=str(torch.__version__))
    if index.exists():
        info = p.read(index)
        if info["identity"] != identity or info["bytes_sha256"] != file_hash(path):
            raise ValueError("Fixed inputs have changed")
        data = torch.load(path, map_location="cpu", weights_only=True)
    else:
        data = {}
        for j, tag in enumerate(("train10", *p.PRIMARY)):
            origin = train if tag == "train10" else test
            data[tag], settings[tag] = fixed(net, origin, tag, plan["attack_batch"],
                                             plan["attack_seed"]+j, device, n if tag == "train10" else len(test))
            print("fixed", tag, check(data[tag], origin.clean[:len(data[tag])]), flush=True)
        info = dict(identity=identity, bytes_sha256=save_tensor(path, data), specs=settings)
    if set(data) != {"train10", *p.PRIMARY}:
        raise ValueError("Missing primary input")
    data.update(archive)
    details = {}
    for name, x in {"clean": test.clean, **data}.items():
        ref = train if name == "train10" else test
        count = n if name == "train10" else len(test)
        result = check(x, ref.clean[:count])
        pred, correct = replay(net, x, ref.labels[:count], device, plan["batch"])
        if name in old and pred != "".join(map(str, old[name].tolist())):
            raise ValueError("Historical raw logits changed in "+name)
        details[name] = dict(**result, original=pred, correct=correct)
    if index.exists() and info["records"] != details:
        raise ValueError("Raw classifications or image hashes changed")
    info["records"] = details
    info["record_sha256"] = json_hash(details)
    atomic_json(index, info)
    print("verified fixed inputs", {k: v["correct"] for k, v in details.items()}, flush=True)
    return data, info
