"""Collect native DDIM outputs for a fixed untouched cohort from the existing attack cache."""

import argparse
import csv
from collections import defaultdict
import json
import random
import time
import torch

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.data import make_dataset
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion


PAST = (
    "test_0_40",
    "sde_test_40_10",
    "teacher_test_50_40",
    "mixed_test_90_40",
    "mixed_sde_test_130_12",
    "mixed_sde_test_142_12",
    "step_geometry_test_154_12",
    "step_geometry_test_166_12_detail",
    "mixed_sde_test_178_7",
)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--count", type=int, default=144)
    p.add_argument("--exclude-protocol", action="append", default=[])
    args = p.parse_args()
    root = ROOT / args.trace
    folder = root / "spatial"
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    used = set(meta["samples"])
    history = {}
    for tag in PAST:
        filename = folder / tag / "pred.csv"
        with filename.open(encoding="utf8") as f:
            used.update(row["sample"] for row in csv.DictReader(f))
        history[tag] = file_hash(filename)
    excluded_protocols = {}
    for tag in args.exclude_protocol:
        filename = folder / tag / "protocol.json"
        detail = json.loads(filename.read_text(encoding="utf8"))
        used.update(detail.get("ids", detail.get("test_ids", [])))
        excluded_protocols[tag] = file_hash(filename)
    dataset = make_dataset(config, "test")
    groups = defaultdict(list)
    for i, record in enumerate(dataset.records):
        if record["output"] not in used:
            groups[record["class"]].append(i)
    seed = 20261225
    rng = random.Random(seed)
    for g in groups.values():
        rng.shuffle(g)
    if not 0 < args.count <= sum(map(len, groups.values())):
        p.error("Requested cohort exceeds untouched test support")
    order = [
        groups[k][i]
        for i in range(max(map(len, groups.values())))
        for k in sorted(groups)
        if i < len(groups[k])
    ][: args.count]
    ids = [dataset.records[i]["output"] for i in order]
    assert len(set(ids)) == args.count and not used.intersection(ids)
    torch.set_num_threads(3)
    dev = torch.device("cuda")
    classifier, ci = load_classifier(
        config["paths"]["base_classifier"], dev, expected_classes=dataset.classes
    )
    assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    del classifier
    cases = config["attacks"]
    cache = MstarStandardAttackInputs(
        config["evaluation"]["standard_mstar_attack_run"], dataset, cases, ci
    )
    model, process, info = load_diffusion(config, dev)
    assert info["sha256"] == meta["checkpoint"]
    sampling = dict(
        config["purification"],
        sampler="ddim",
        noise_steps=180,
        sampling_steps=20,
        ddim_eta=0.0,
    )
    purifier = DiffusionPurifier(
        model, process, config["diffusion"]["model"], sampling
    ).eval()
    tag = f"ddim_profile_new_{args.count}"
    out = folder / tag
    out.mkdir(exist_ok=False)
    proto = dict(
        n=args.count,
        class_support={
            k: sum(s.split("/")[1] == k for s in ids) for k in sorted(groups)
        },
        ids=ids,
        sampling=sampling,
        checkpoint=info["sha256"],
        classifier=ci["sha256"],
        cache=cache.provenance,
        sampling_seed=meta["seed"],
        excluded_file_hashes=history,
        selection_seed=seed,
        excluded_protocol_hashes=excluded_protocols,
    )
    (out / "protocol.json").write_text(json.dumps(proto, indent=2), encoding="utf8")
    gen = torch.Generator(device=dev).manual_seed(meta["seed"])
    start = time.perf_counter()
    for j in range(0, len(order), 10):
        data = [dataset[i] for i in order[j : j + 10]]
        imgs, labels, keys = zip(*data)
        image = torch.stack(imgs).to(dev)
        y = torch.tensor(labels, device=dev)
        noise = torch.randn(image.shape, device=dev, generator=gen)
        t = torch.full((len(image),), 179, device=dev, dtype=torch.long)
        inputs = {"clean": image}
        inputs.update(
            {c["algorithm"]: cache.batch(c["name"], image, y, keys) for c in cases}
        )
        for name, observed in inputs.items():
            initial = process.q_sample(2 * observed - 1, t, noise=noise)
            cleaned = ((purifier._reverse(initial) + 1) * 0.5).clamp(0, 1)
            torch.save(
                dict(ids=keys, x=observed.cpu(), z=cleaned.cpu()),
                out / f"{name}_{j:03d}.pt",
            )
        print(j + len(keys), round(time.perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    main()
