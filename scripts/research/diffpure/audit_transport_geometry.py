"""Offline geometry on the full test split and paired transfer to MobileNet-v1."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from collect_transport_full import (
    DEFAULT, LEVELS, atomic_json, file_hash, json_hash, radial_dct,
    read, resolve_path,
)
from fit_transport_full import batches, estimate, features, load_models
from report_transport_full import DOCS, write
from score_transport_full import evaluate_batch, rms
from advpur.common.models.classifier import Normalize


def mobile_classifier(path, spec, expected_hash):
    """Reconstruct the legacy grayscale MobileNet-v1, then verify archived predictions."""
    if file_hash(path) != expected_hash:
        raise ValueError("Unexpected MobileNet source")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if (ck["architecture"] != "mobilenet_v1_gray_mstar" or ck["image_size"] != 128
            or ck["class_names"] != spec["classifier"]["classes"]
            or ck["dataset_manifest_sha256"] != spec["config"]["resources"]["manifest_sha256"]
            or ck["dataset_version"] != spec["config"]["dataset"]["version"]):
        raise ValueError("Unexpected MobileNet data or classes")
    nn = torch.nn

    def block(cin, cout, k, stride, groups=1):
        return [nn.Conv2d(cin, cout, k, stride, k//2, groups=groups, bias=groups > 1),
                nn.BatchNorm2d(cout), nn.ReLU()]

    layers = block(1, 32, 3, 2)
    cin = 32
    for cout in [64, 128, 128, 256, 256, *([512]*6), 1024, 1024]:
        layers.extend(block(cin, cin, 3, 2 if cout > cin and cin >= 64 else 1, cin))
        layers.extend(block(cin, cout, 1, 1))
        cin = cout
    net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cin, 10))
    net.load_state_dict(ck["state_dict"], strict=True)
    return nn.Sequential(Normalize(ck["normalization_mean"], ck["normalization_std"]), net).eval()


def verify_mobile(rows, cache):
    root = Path(cache["path"])
    if file_hash(root / "inputs.json") != cache["inputs_sha256"]:
        raise ValueError("Changed sample order")
    lookup = {s["path"]: s["id"] for s in read(root / "inputs.json")["samples"]}
    for route, case in cache["cases"].items():
        folder = root / case["group"]
        scores = folder / "scores.npz"
        if (file_hash(folder / "manifest.json") != case["manifest_sha256"] or
                file_hash(scores) != read(folder / "manifest.json")["scores_sha256"]):
            raise ValueError("Changed MobileNet reference")
        with np.load(scores) as data:
            for key, name in (("clean", "clean_predictions"), (route, "adv_predictions")):
                cmp = [r for r in rows if r["method"] == "raw" and r["route"] == key]
                matches = sum(r["prediction"] == data[name][lookup[r["sample"]]] for r in cmp)
                print(key, "matched", matches, "of", len(cmp))
                if matches != 200:
                    raise ValueError("Cannot reproduce cached MobileNet predictions")


def cosine(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1))


def auc(clean, attack):
    ordered = np.sort(clean)
    lo = np.searchsorted(ordered, attack, side="left")
    hi = np.searchsorted(ordered, attack, side="right")
    return float((lo+hi).mean() / (2*len(clean)))


@torch.no_grad()
def geometry(out, spec, models, dest):
    metrics = []
    repeat = iter(batches(out, spec, "repeat"))
    for i, batch in enumerate(batches(out, spec, "test")):
        views = batch["views"]
        x, q0 = (views["clean"][k] for k in ("x", "q"))
        again = next(repeat) if i < 20 else None
        if again and again["ids"] != batch["ids"]:
            raise ValueError("Repeat split mismatch")
        for route, v in views.items():
            f = features(v["x"])
            pred = estimate(models, "predict", f, v["q"], 6101)
            r = v["q"] - pred
            perturb = radial_dct(F.avg_pool2d((v["x"]-x)*255, 4), high=1/8)
            field = estimate(models, "full", f, v["q"]) * 255
            for j, level in enumerate(LEVELS):
                q = v["q"][:, j:j+1]
                res = r[:, j:j+1]
                base = q0[:, j:j+1]
                values = dict(q_rms=rms(q), residual_rms=rms(res), all_rms=rms(r),
                              prediction_vs_clean_rms=rms(pred[:, j:j+1]-base))
                if route != "clean":
                    values.update(paired_cos=cosine(q-base, perturb),
                                  residual_cos=cosine(res, perturb),
                                  paired_rms=rms(q-base),
                                  predicted_shift_cos=cosine(pred[:, j:j+1]-base, perturb),
                                  neg_transport_cos=cosine(-field, perturb))
                if again:
                    values["repeat_cos"] = cosine(q, again["views"][route]["q"][:, j:j+1])
                for k, sid in enumerate(batch["ids"]):
                    metrics.append(dict(sample=sid, route=route, level=level,
                                        **{name: float(vec[k]) for name, vec in values.items()}))
    summaries = []
    for level in LEVELS:
        for route in ("clean", "pgd", "autoattack"):
            rows = [m for m in metrics if m["route"] == route and m["level"] == level]
            if len(rows) != 2425 or sum("repeat_cos" in m for m in rows) != 200:
                raise ValueError("Missing response data")
            summary = dict(level=level, route=route, n=len(rows), n_repeat=200)
            for name in ("q_rms", "residual_rms", "all_rms", "prediction_vs_clean_rms",
                         "repeat_cos", "paired_cos", "residual_cos", "paired_rms",
                         "predicted_shift_cos", "neg_transport_cos"):
                values = [m[name] for m in rows if name in m]
                summary[name] = round(float(np.mean(values)), 6) if values else ""
            for name in ("residual_rms", "all_rms"):
                clean = [m[name] for m in metrics if m["level"] == level and m["route"] == "clean"]
                summary[name+"_auc"] = round(auc(clean, [m[name] for m in rows]), 6) if route != "clean" else ""
            summaries.append(summary)
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "geometry.csv", summaries)
    print(summaries[-3:])


@torch.no_grad()
def mobile_target(out, spec, models, path):
    protocol = read(out / "transfer/protocol.json")
    target = protocol["cache"]["mob8"]["classifier_sha256"]
    model = mobile_classifier(resolve_path(path), spec, target)
    thresholds = read(out / "transfer.json")["thresholds"]
    rows = []
    for j in range(0, len(protocol["ids"]), 10):
        path = out / "transfer" / f"{j:04d}.pt"
        if read(path.with_suffix(".json")) != [json_hash(protocol), file_hash(path)]:
            raise ValueError("Unexpected transfer batch")
        batch = torch.load(path, weights_only=True, map_location="cpu")
        if list(batch["ids"]) != protocol["ids"][j:j+10]:
            raise ValueError("Changed transfer cohort")
        rng = torch.Generator().manual_seed(8501+j)
        rows.extend(evaluate_batch(model, models, batch, "mobile", thresholds, "cpu", rng))
    verify_mobile(rows, protocol["cache"]["mob8"])
    csv_path = out / "mobile.csv"
    write(csv_path, rows)
    atomic_json(out / "mobile.json", dict(sha256=file_hash(csv_path), code=file_hash(Path(__file__)),
                target=target, protocol=json_hash(protocol), thresholds=thresholds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--dest", default=DOCS)
    parser.add_argument("--mobile", required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    out = resolve_path(args.output)
    spec = read(out / "protocol.json")
    if read(out / "collected.json")["protocol"] != json_hash(spec):
        raise ValueError("Unverified collection")
    models = load_models(out, spec, "cpu")
    geometry(out, spec, models, resolve_path(args.dest))
    mobile_target(out, spec, models, args.mobile)
