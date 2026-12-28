"""Cross-check the four imported classifiers against the bundle and the historical split."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys

import torch

from import_mstar_linear import DEST, ROOT, VERSION, digest, validate

sys.path.insert(0, str(ROOT / "src"))
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.config import load_config, resolve_path
from advpur.common.data import make_dataset, dataset_fingerprint, make_loader
from advpur.common.models.classifier import load_classifier

REFERENCE = "03f17f839aa3547aef620cf384334c2c24845c370d9964ce1ccd23bfd50a2a3b"
BASE = "configs/common/verify_existing.yaml"


def compare_split(source, old):
    def records(info):
        return {r["output"]: (r["source_sha256"], r["model_split"], r["class"], r["png_sha256"])
                for r in info["records"]}
    a, b = records(source), records(old)
    if (a.keys() != b.keys() or any(a[k][:3] != b[k][:3] for k in a)
            or source["class_names"] != old["class_names"]):
        raise ValueError("Image identity, split or class order changed between the paired datasets")
    return dict(unchanged_membership=len(a), changed_png_files=sum(a[k][3] != b[k][3] for k in a))


def verify_reference(name, path, classifier, images, expected_arch):
    file = DEST / "mstar_linear/mstar.py"
    if digest(file) != REFERENCE:
        raise ValueError("Unexpected bundle reference implementation")
    spec = importlib.util.spec_from_file_location("bundled_mstar", file)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["architecture"] != expected_arch or payload["dataset_version"] != VERSION:
        raise ValueError("Checkpoint differs from the configured reader")
    cls = source.MstarResNet18 if name == "resnet18" else source.MstarClassifier
    other = cls(payload).eval().requires_grad_(False)
    x = images.detach().requires_grad_()
    logits = classifier(x)
    original = other(x)
    torch.testing.assert_close(logits, original, rtol=0, atol=0)
    grad = torch.autograd.grad(logits.square().sum(), x)[0]
    baseline = torch.autograd.grad(original.square().sum(), x)[0]
    torch.testing.assert_close(grad, baseline, rtol=0, atol=0)
    if not grad.isfinite().all() or not grad.abs().sum() > 0:
        raise ValueError("Invalid input gradient")
    return dict(count=len(images), logits_exact=True, input_gradient_exact=True, gradient_norm=float(grad.norm()))


@torch.inference_mode()
def evaluate(reader, split):
    preds, counts = [], [0] * len(split.classes)
    for x, y, _ in make_loader(split, {"batch_size": 32}):
        scores = reader(x)
        if not scores.isfinite().all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Invalid input or score")
        labels = scores.argmax(1)
        preds.extend(labels.tolist())
        for idx in y[y == labels].tolist():
            counts[idx] += 1
    return dict(n=len(preds), correct=sum(counts), per_class_correct=counts, predictions=json_hash(preds))


def verify(check_old=False):
    result = validate(DEST)
    cfg = load_config(BASE)
    catalog = json.loads((DEST / "mstar_linear/catalog.json").read_text(encoding="utf-8"))
    source = json.loads((DEST / "data/mstar_soc/conversion_manifest.json").read_text(encoding="utf-8"))
    if check_old:
        old_cfg = load_config(BASE, overlays=["configs/common/mstar_v3.yaml"])
        old_file = resolve_path(old_cfg["dataset"]["root"]) / "conversion_manifest.json"
        if digest(old_file) != source["paired_sqrt_manifest_sha256"]:
            raise ValueError("Legacy v3 manifest differs")
        result["legacy"] = compare_split(source, json.loads(old_file.read_text(encoding="utf-8")))
    result.update(torch=str(torch.__version__), device="cpu", reference_sha256=REFERENCE, readers={}, splits={})
    splits = {}
    for part in ("train", "val", "test"):
        splits[part] = ds = make_dataset(cfg, part, full=True)
        identity = dataset_fingerprint(ds)
        identity.pop("root")
        result["splits"][part] = identity
    images = torch.stack([splits["val"][i][0] for i in (0, len(splits["val"]) // 2)])
    ds = splits["test"]
    for name, meta in catalog["models"].items():
        setup = load_config(BASE, overlays=[f"configs/classifiers/mstar_linear_{name}.yaml"])
        settings = setup["classifier"]
        path = resolve_path(settings["checkpoint"])
        if settings["sha256"] != meta["sha256"] or path != DEST / f"mstar_linear/weights/{name}.pt":
            raise ValueError(f"Incorrect binding for {name}")
        reader, info = load_classifier(path, "cpu", ds.classes, expected_data=dataset_fingerprint(ds), settings=settings)
        report = verify_reference(name, path, reader, images, settings["architecture"])
        report.update({k: info[k] for k in ("sha256", "architecture", "mean", "std")})
        for part in ("val", "test"):
            report[part] = evaluate(reader, splits[part])
        result["readers"][name] = report
        print(name, "exact", report["val"]["correct"], "/", len(splits["val"]),
              report["test"]["correct"], "/", len(ds), flush=True)
        del reader
        gc.collect()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-v3", action="store_true")
    parser.add_argument("--out", default="outputs/shared/mstar_soc_linear_v1/classifiers.json")
    args = parser.parse_args()
    torch.set_num_threads(3)
    report = verify(args.compare_v3)
    atomic_json(resolve_path(args.out), report)
