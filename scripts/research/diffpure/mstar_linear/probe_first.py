"""Frozen first-prediction pilot. Only small training probes see training labels."""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, json_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import cross_read as cr, first_geometry as fg, first_local
from advpur.research.diffpure.mstar_linear import inference, readout, resources, sampled
from advpur.research.diffpure.mstar_linear.resources import read_json, tensor_digest
from advpur.research.diffpure.reference_mechanism.ablation import estimate

FOLDER = "first_geometry_v1"


def training_data(cfg, report):
    data = resources.read_chips(cfg)
    path = resolve_path(report["pair_file"])
    meta = read_json(path.with_name("manifest.json"))
    recipe = meta["recipe"]
    if (recipe["manifest"] != resources.MANIFEST or recipe["classifier"] != resources.READER
            or meta["sha256"] != report["pairs"] or file_hash(path) != report["pairs"]
            or recipe["attack"] != cfg["linear_retraining"]["attack"]):
        raise ValueError("Wrong linear MSTAR training pair or classifier")
    resources.check_pairs(data, recipe, torch.load(path, map_location="cpu", weights_only=True))
    train = data["train"]
    chosen = fg.subset(train.labels)
    return train.clean[chosen], train.observed[chosen], train.labels[chosen], [train.ids[i] for i in chosen]


@torch.no_grad()
def collect(model, net, x, field, group, device):
    """Keep intermediate prediction maps only for the small local regression diagnostic."""
    start = time.monotonic()
    full = group in ("train", "clean", cr.RESNET)
    extra = group in inference.EXTRA_READERS
    memory = defaultdict(list)
    for values, noise in zip(x.split(10), field.split(10), strict=True):
        a, z = values.to(device), noise.to(device)
        pur = model.purifier
        if extra:
            images = {"first": estimate(pur.process, pur.noise_model, a, z, 100, 180)}
        else:
            images = fg.observe(pur, a, z, trajectory=full)
        other = estimate(pur.process, pur.noise_model, a, -z, 100, 180)
        memory["pair"].append(((images["first"]+other)*.5).cpu())
        if extra:
            continue
        for tag, image in images.items():
            if not image.isfinite().all() or image.min() < 0 or image.max() > 1:
                raise ValueError("Invalid estimated image")
            means = fg.features(net, image)
            memory["feat_"+tag].append(torch.cat(means, 1).cpu())
            if group in ("clean", cr.RESNET):
                memory["image_"+tag].append(image.cpu())
                memory["fc_"+tag].append(net.backbone.fc(means[-1]).argmax(1).cpu())
    out = {k: torch.cat(v) for k, v in memory.items()}
    print("collected", group, len(x), round(time.monotonic()-start, 2), "s", flush=True)
    return out


def check_overlap(samples, previous):
    for key, source in cr.ANCHORS.items():
        for tag, network, version in (("raw", "input", "input"), ("ddim20", "shared", "unguided")):
            pred = samples[key]["fc_"+tag]
            prior = previous["decisions"][network][key][version][cr.RESNET]
            if "".join(map(str, pred.tolist())) != prior:
                raise ValueError(f"Original predictions were not reproduced: {source}/{tag}")


def run(cfg, device, arithmetic):
    report = read_json(inference.RECORDS/"training.json")
    previous = read_json(inference.RECORDS/"vgg_vit200.json")
    train, train_adv, labels, ids = training_data(cfg, report)
    test, sources, _ = cr.inputs(cfg, read_json(inference.RECORDS/"sample200.json"))
    if set(ids) & set(test.ids) or test.fingerprint != previous["protocol"]["dataset"]:
        raise ValueError("Changed cohort or overlapping sample IDs")
    model, net = inference.load_trained("shared", device)
    if any(p.requires_grad for m in (model, net) for p in m.parameters()) or (model.actual, model.condition) != (100, 180):
        raise ValueError("Expected a frozen shared 100/180 observer")
    train_z = readout.fields(train, fg.TRAIN_SEED, 48, device)
    test_z = readout.fields(test.clean, sampled.settings(cfg)["seed"], 48, device)
    if (tensor_digest([test_z]) != previous["protocol"]["field"] or previous["protocol"]["arithmetic"] != arithmetic):
        raise ValueError("Unexpected test field or arithmetic")
    protocol = dict(scope="exploratory_fixed_PGD_linear_MSTAR", dataset=resources.VERSION,
                    manifest=resources.MANIFEST, classifier=resources.READER, weights=report["stages"]["shared"]["sha256"],
                    paired_train=report["pairs"], sample_seed=fg.SAMPLE_SEED, train_ids=json_hash(ids),
                    train_n=len(train), train_seed=fg.TRAIN_SEED, train_field=tensor_digest([train_z]),
                    test_ids=json_hash(test.ids), test_n=len(test), test_field=tensor_digest([test_z]),
                    archive=test.fingerprint["attacks"], batch=10, arithmetic=arithmetic, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(device), reference=[100, 180], weak_subtraction=100,
                    sigma_gray={str(k): 255*fg.sigma(model.purifier.process, k) for k in (100, 180)},
                    trajectory=dict(start=180, steps=20, estimates=[1, 10, 20]), penalty=fg.PENALTY,
                    code={Path(p).name: file_hash(p) for p in (__file__, fg.__file__, fg.tr.__file__, first_local.__file__)})
    root = resolve_path(cfg["linear_retraining"]["output"])/FOLDER
    samples = {}
    for name, values in {"train": train, "train_pgd": train_adv, **sources}.items():
        z = train_z if name.startswith("train") else test_z
        samples[name] = collect(model, net, values, z, name, device)
    check_overlap(samples, previous)
    # Save only the small pooled descriptors and per-image numbers. No full image/trajectory cache.
    pixel = first_local.pixel_test(samples, net, device)
    local = first_local.local_test(samples, train, train_adv, sources, test, net, device)
    compact = {k: {tag: v for tag, v in data.items() if tag.startswith(("fc_", "feat_"))}
               for k, data in samples.items() if k not in inference.EXTRA_READERS}
    payload = dict(protocol=protocol, train=labels, test=test.labels, descriptors=compact, pixel=pixel, local=local)
    digest = resources.save_tensor(root/"probe.pt", payload)
    atomic_json(root/"probe.json", dict(protocol=protocol, sha256=digest))
    print("done", digest, "peak MiB", round(torch.cuda.max_memory_allocated()/2**20), flush=True)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"))
