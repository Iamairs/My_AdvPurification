"""Small frozen-model pilot. Keep the unavailable clean-chip controls separate from proxy views."""
from __future__ import annotations

from collections import defaultdict
import csv
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import cross_read as cr, first_bias as fb, first_controls as ctl
from advpur.research.diffpure.mstar_linear import first_geometry as fg, inference, readout, resources, sampled
from advpur.research.diffpure.mstar_linear import specialist, validation
from advpur.research.diffpure.mstar_linear.resources import read_json, tensor_digest
from advpur.research.diffpure.reference_mechanism.image_measures import measures
from scripts.research.diffpure.mstar_linear.describe_first import DOC, FOLDER, layers, save


def digits(values):
    return "".join(map(str, values.tolist()))


@torch.no_grad()
def collect(model, inputs, z, other, params, device):
    pieces = defaultdict(list)
    for x, a, b in zip(inputs.split(10), z.split(10), other.split(10), strict=True):
        batch = fb.variants(model, x.to(device), a.to(device), b.to(device), params)
        for k, v in batch.items():
            if v.shape != x.shape or not v.isfinite().all() or v.min() < 0 or v.max() > 1:
                raise ValueError("Invalid proxy image")
            pieces[k].append(v.cpu())
    return {k: torch.cat(v) for k, v in pieces.items()}


@torch.no_grad()
def grade(images, clean, readers, device):
    store = defaultdict(list)
    for y, x in zip(images.split(10), clean.split(10), strict=True):
        y, x = y.to(device), x.to(device)
        for k, net in readers.items():
            store[k].append(validation.predictions(net, y).cpu())
        for k, values in measures(y, x).items():
            store[k].append(values.cpu())
    return {k: torch.cat(v) for k, v in store.items()}


def summarize(source, grades, normal, labels):
    rows = []
    for tag, row in grades.items():
        current = dict(source=source, method=tag, n=len(labels))
        correct = {k: row[k] == labels for k in cr.GUIDES}
        current.update({k: int(v.sum()) for k, v in correct.items()})
        current["all_correct"] = int(torch.stack(list(correct.values())).all(0).sum())
        current["lost_clean"] = ""
        current["strict_recovery"] = ""
        metrics = []
        for m in ("rmse", "ssim", "bright_iou", "edge_cos"):
            current[m] = float(row[m].double().mean())
            delta = row[m]-grades["input"][m]
            metrics.append(delta < 0 if m == "rmse" else delta > 0)
        better = torch.stack(metrics).all(0)
        current["all_improved"] = int(better.sum())
        if source == "clean":
            current["lost_clean"] = int(((normal["input"][cr.RESNET] == labels) & ~correct[cr.RESNET]).sum())
        else:
            failed = (normal["input"][source] == labels) & (grades["input"][source] != labels)
            current["strict_recovery"] = int((failed & correct[source] & better).sum())
        rows.append(current)
    return rows


@torch.no_grad()
def split_response(source, clean, observed, net, probe, labels, device):
    delta = observed["input"]-clean["input"]
    ratio, components = fb.separate(delta, observed["first"]-clean["first"])
    rows = []
    for tag, part in components.items():
        view = (clean["first"]+part).clamp(0, 1)
        h = torch.cat([fg.features(net, v.to(device))[-1].cpu() for v in view.split(10)])
        prediction = fg.scores(probe, h)
        rows.append(dict(source=source, component=tag, n=len(delta), mean_projection_full=float(ratio.mean()),
                         negative_full=int((ratio < 0).sum()), rms=float(fb.local.rms(view-clean["first"]).mean()),
                         probe_correct=fg.count(prediction, labels)))
    return rows


def check(source, grades, prior, cache):
    for key in cr.GUIDES:
        if (digits(grades["input"][key]) != prior["input"][source]["input"][key]
                or digits(grades["ddim"][key]) != prior["shared"][source]["unguided"][key]
                or not torch.equal(grades["local"][key], cache["results"][source]["with_first"][key])):
            raise ValueError("Baseline image decisions did not reproduce")
    for metric in ("rmse", "ssim", "bright_iou", "edge_cos"):
        torch.testing.assert_close(grades["local"][metric], cache["results"][source]["with_first"][metric])


def run(cfg, device, arithmetic):
    record = read_json(DOC/"protocol.json")
    path = resolve_path(cfg["linear_retraining"]["output"])/FOLDER/"probe.pt"
    if file_hash(path) != record["sha256"]:
        raise ValueError("Wrong first study cache")
    cached = torch.load(path, weights_only=True, map_location="cpu")
    previous = read_json(inference.RECORDS/"vgg_vit200.json")
    test, inputs, _ = cr.inputs(cfg, read_json(inference.RECORDS/"sample200.json"))
    z = readout.fields(test.clean, sampled.settings(cfg)["seed"], 48, device)
    other = readout.fields(test.clean, ctl.SECOND_SEED, 48, device)
    if (cached["protocol"] != record["protocol"] or cached["protocol"]["arithmetic"] != arithmetic
            or test.fingerprint != previous["protocol"]["dataset"] or not torch.equal(cached["test"], test.labels)
            or tensor_digest([z]) != cached["protocol"]["test_field"]
            or tensor_digest([other]) != read_json(DOC/"controls.json")["second_field"]):
        raise ValueError("Unmatched dataset or random fields")
    model, net = inference.load_trained("shared", device)
    readers = {cr.RESNET: net, **{k: specialist.classifier_for(k, test.fingerprint, device)[0]
                                 for k in inference.EXTRA_READERS}}
    probe = fg.fit(layers(cached["descriptors"], "train", "first")[-1], cached["train"])
    rows, parts, decisions = [], [], {}
    for source in cr.SOURCES:
        views = collect(model, inputs[source], z, other, cached["local"]["filters"]["with_first"], device)
        if source == "clean":
            clean = views
        else:
            # Everything above is computed from just the current input. Only these controls use x.
            views["oracle"] = fb.transport(views["first"], test.clean, clean["first"])
            views["oracle_negated"] = fb.transport(clean["first"], test.clean, views["first"])
            parts.extend(split_response(source, clean, views, net, probe, test.labels, device))
        grades = {tag: grade(y, test.clean, readers, device) for tag, y in views.items()}
        if source == "clean":
            normal = grades
        check(source, grades, previous["decisions"], cached["local"])
        current = summarize(source, grades, normal, test.labels)
        decisions[source] = {tag: {k: digits(item[k]) for k in readers} for tag, item in grades.items()}
        rows.extend(current)
        print(source, [(r["method"], r.get(source, r[cr.RESNET]), round(r["rmse"], 3)) for r in current], flush=True)
    expected = sum(int(y) == int(p) for y, p in zip(test.labels, record["decisions"]["first"]["pgd"], strict=True))
    with (DOC/"oracle.csv").open(encoding="utf-8") as stream:
        target = next(int(r["correct"]) for r in csv.DictReader(stream)
                      if r["stage"] == "first" and r["direction"] == "response")
    if (parts[0]["probe_correct"] != expected or next(r[cr.RESNET] for r in rows
            if r["source"] == cr.RESNET and r["method"] == "oracle") != target):
        raise ValueError("First control did not reproduce")
    save(DOC/"bias.csv", rows)
    save(DOC/"components.csv", parts)
    atomic_json(DOC/"bias.json", dict(scope="exploratory_proxy_and_offline_oracle", original=record["sha256"],
                code={Path(p).name: file_hash(p) for p in (__file__, fb.__file__)}, decisions=decisions,
                tables={key: file_hash(DOC/(key+".csv")) for key in ("bias", "components")}))
    print("complete", len(rows), len(parts), "peak MiB", round(torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"))
