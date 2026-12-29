"""Recount paired VGG/ViT decisions without running a classifier or a purifier."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT))
from advpur.common.artifacts import atomic_json, file_hash, json_hash
from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear import cross_read as cr, inference, sampled, specialist
from advpur.research.diffpure.mstar_linear.resources import configuration, read_json
from scripts.research.diffpure.mstar_linear.audit import write_rows
from scripts.research.diffpure.mstar_linear.describe import fonts

DOC = inference.RECORDS
METRICS = ("rmse", "ssim", "bright_iou", "edge_cos")


def check(name, results, n):
    expected = {"input"} if name == "input" else {"final"}
    if name in inference.SPECIALISTS:
        expected = {"unguided", "reference", *cr.GUIDES}
    if set(results) != expected:
        raise ValueError("Missing or extra evaluation stage")
    for stage, values in results.items():
        keys = set(cr.GUIDES) if stage == "reference" else {*cr.READERS, *METRICS}
        if set(values) != keys or any(len(v) != n for v in values.values()):
            raise ValueError("Incomplete readouts")
        for key, vector in values.items():
            if key in METRICS:
                if not all(map(math.isfinite, vector)):
                    raise ValueError("Non-finite image metric")
            elif any(type(x) is not int or not 0 <= x < 10 for x in vector):
                raise ValueError("Invalid class decision")


def recount(data, labels):
    """Keep the attack source, image guidance, and classifier as distinct dimensions."""
    images, guides = [], []
    for name, routes in data.items():
        for source, results in routes.items():
            check(name, results, len(labels))
            raw = data["input"][source]["input"]
            for stage, values in results.items():
                if stage == "reference":
                    continue
                row = dict(model=name, pgd_source=source, image=stage, n=len(labels))
                correct = {k: np.asarray(values[k]) == labels for k in cr.READERS}
                for key, hit in correct.items():
                    before = np.asarray(raw[key]) == labels
                    row[key+"_correct"] = int(hit.sum())
                    row[key+"_gained"] = int((~before & hit).sum())
                    row[key+"_lost"] = int((before & ~hit).sum())
                row["vgg_vit_both_correct"] = int(np.logical_and.reduce([correct[k] for k in inference.EXTRA_READERS]).sum())
                row["all_four_correct"] = int(np.logical_and.reduce(list(correct.values())).sum())
                row.update({k: float(np.mean(values[k])) for k in METRICS})
                images.append(row)
            if "reference" not in results:
                continue
            for k in inference.EXTRA_READERS:
                preds = {tag: np.asarray(values[k]) for tag, values in results.items()}
                hit = {tag: v == labels for tag, v in preds.items()}
                before, ref, after, anchor = (hit[tag] for tag in ("unguided", "reference", k, cr.RESNET))
                row = dict(model=name, pgd_source=source, classifier=k, n=len(labels),
                           unguided=int(before.sum()), reference=int(ref.sum()), resnet_guided=int(anchor.sum()),
                           matched=int(after.sum()), gained_vs_unguided=int((after & ~before).sum()),
                           lost_vs_unguided=int((~after & before).sum()), gained_vs_resnet=int((after & ~anchor).sum()),
                           lost_vs_resnet=int((~after & anchor).sum()), reference_agreement=int((preds[k] == preds["reference"]).sum()),
                           correct_base_wrong_reference=int((before & ~ref).sum()),
                           lost_with_wrong_reference=int((before & ~ref & ~after).sum()),
                           wrong_base_correct_reference=int((~before & ref).sum()),
                           gained_with_correct_reference=int((~before & ref & after).sum()))
                guides.append(row)
    return images, guides


def paired(data, labels):
    """Compare alternatives on identical originals. Report both directions of each change."""
    rows = []
    for key in inference.EXTRA_READERS:
        for source in ("clean", cr.RESNET, key):
            comparisons = [("native", "b0", "final"), ("b0", "d1", "final")]
            for stage in ("unguided", cr.RESNET, key):
                comparisons.extend([("shared", "direct75_120", stage), ("direct75_120", "direct75_20", stage)])
            for a, b, stage in comparisons:
                u, v = (np.asarray(data[m][source][stage][key]) == labels for m in (a, b))
                rows.append(dict(classifier=key, pgd_source=source, image=stage, first=a, second=b,
                                 n=len(labels), first_only=int((u & ~v).sum()), second_only=int((~u & v).sum()),
                                 both=int((u & v).sum()), neither=int((~u & ~v).sum())))
    return rows


def figure(rows, destination):
    """Accuracies on a common 0-100% scale, keeping each attack source explicit."""
    cn, font = fonts()
    canvas = Image.new("RGB", (1490, 1100), "white")
    draw = ImageDraw.Draw(canvas)
    ink, mute = "#142e42", "#52687b"
    colors = ["#586c82", "#3676b2", "#007967"]
    def text(x, y, label, size=22, fill=ink, anchor="lm"):
        draw.text((x, y), label, font=font(size), fill=fill, anchor=anchor)

    text(40, 52, "攻击来源与引导方式如何影响净化后的识别？" if cn else "Accuracy by attack source and guide", 35)
    text(41, 105, ("线性 MSTAR   /   同一批 200 张原片   /   PGD-20，预算 8/255   /   各列为图像分类准确率"
                   if cn else "Linear MSTAR   /   200 paired chips   /   PGD-20 at 8/255   /   image accuracy"), 22, mute)
    index = {(r["model"], r["pgd_source"], r["image"]): r for r in rows}
    setup = [("input", "未净化" if cn else "Input", "input"),
             ("native", "原生 DiffPure" if cn else "DiffPure", "final"), ("b0", "B0", "final"), ("d1", "D1", "final")]
    for key, label in (("shared", "shared"), ("direct75_120", "direct75 / 120"), ("direct75_20", "direct75 / 20")):
        setup.extend([(key, label, stage) for stage in ("unguided", cr.RESNET, "self")])
    guides = {"unguided": "校正前" if cn else "Before", cr.RESNET: "ResNet-18", "self": "自身" if cn else "Self"}
    text(42, 214, "净化模型" if cn else "Purifier", 21, mute)
    text(262, 214, "引导网络" if cn else "Guide", 21, mute)
    for j, (reader, title, short) in enumerate(zip(inference.EXTRA_READERS, ["VGG-19", "ViT-Tiny/16"],
                                                  ["VGG", "ViT"], strict=True)):
        left = 405+j*532
        text(left+258, 164, title, 26, ink, "mm")
        for col, source in enumerate(("clean", cr.RESNET, reader)):
            x = left+col*172
            label = ["干净图" if cn else "Clean", "ResNet PGD", short+" PGD"][col]
            text(x+86, 214, label, 20, colors[col], "mm")
            for i, (name, model, stage) in enumerate(setup):
                y = 274+55*i+10*((i-1)//3 if i > 3 else 0)
                if i in (0, 4, 7, 10):
                    draw.line((left, y-31, left+515, y-31), fill="#c8d5df", width=2)
                if not j and not col:
                    if i <= 3 or i in (5, 8, 11):
                        text(42, y, model, 23)
                    text(262, y, guides.get(stage, "—"), 20, mute)
                    if i in (0, 4, 7, 10):
                        draw.line((40, y-31, 390, y-31), fill="#c8d5df", width=2)
                r = index[name, source, reader if stage == "self" else stage]
                value = 100*r[reader+"_correct"]/r["n"]
                text(x+86, y-5, f"{value:.1f}%", 23, ink, "mm")
                draw.rectangle((x+17, y+14, x+155, y+18), fill="#ebf0f4")
                if value:
                    draw.rectangle((x+17, y+14, x+17+round(138*value/100), y+18), fill=colors[col])
    text(42, 1042, ("PGD 列名标明攻击针对的分类器。自身引导使用本列读图分类器及其配套 MLP。"
                    if cn else "PGD headers name the attacked classifier. Self uses the reader and its own MLP."), 21, mute)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def audit():
    cfg = configuration()
    root = resolve_path(cfg["linear_retraining"]["output"])/cr.FOLDER
    completed = read_json(root/"complete.json")
    protocol = completed["protocol"]
    previous = read_json(DOC/"sample200.json")
    chips, _, archived = cr.inputs(cfg, previous)
    if (completed["ids"] != chips.ids or completed["labels"] != chips.labels.tolist()
            or set(protocol["classifiers"]) != set(cr.READERS)
            or protocol["dataset"] != chips.fingerprint or protocol["arithmetic"] != previous["arithmetic"]
            or protocol["settings"] != {k: v for k, v in sampled.settings(cfg).items() if k != "independent_classifier"}
            or set(completed["files"]) != set(cr.MODELS)):
        raise ValueError("Changed sample, arithmetic or incomplete model list")
    for key, digest in protocol["classifiers"].items():
        spec = cfg["classifier"] if key == cr.RESNET else specialist.classifier_settings(key)
        if spec["sha256"] != digest or file_hash(resolve_path(spec["checkpoint"])) != digest:
            raise ValueError("Classifier checkpoint mismatch")
    for filename, digest in protocol["records"].items():
        if file_hash(DOC/filename) != digest:
            raise ValueError("Training or baseline report changed")
    code = [Path(__file__).with_name("sample_vgg_vit.py"), cr.__file__, sampled.__file__, inference.__file__]
    if protocol["code"] != {Path(p).name: file_hash(p) for p in code}:
        raise ValueError("Scoring implementation differs from the recorded run")
    data = {}
    for name in cr.MODELS:
        if set(completed["files"][name]) != set(cr.SOURCES):
            raise ValueError("Missing PGD source")
        data[name] = {}
        for source in cr.SOURCES:
            path = root/name/(source+".json")
            saved = read_json(path)
            results = saved["results"]
            if (file_hash(path) != completed["files"][name][source] or saved["sha256"] != json_hash(results)
                    or saved["binding"] != dict(name=name, source=source, protocol=json_hash(protocol))):
                raise ValueError("Different weights, input or per-image statistics")
            if source in cr.ANCHORS:
                cr.replay(previous, chips, name, source, results, protocol["field"])
            data[name][source] = results
    labels = chips.labels.numpy()
    images, guides = recount(data, labels)
    if len(images) != 64 or len(guides) != 24:
        raise ValueError("Incomplete cross-reader design")
    agreement = {k: int((np.asarray(data["input"][k]["input"][k]) == values.numpy()).sum())
                 for k, values in archived.items()}
    files = {"vgg_vit_images.csv": images, "vgg_vit_guides.csv": guides, "vgg_vit_paired.csv": paired(data, labels)}
    for filename, rows in files.items():
        write_rows(DOC/filename, rows)
    plot = DOC.parent/"figures/vgg_vit200.png"
    figure(images, plot)
    # One decimal digit per decision, in the pre-registered interleaved class order.
    decisions = {name: {source: {tag: {k: "".join(map(str, v)) for k, v in values.items() if k in cr.READERS}
                                  for tag, values in results.items()} for source, results in routes.items()}
                 for name, routes in data.items()}
    atomic_json(DOC/"vgg_vit200.json", dict(protocol=protocol, output=root.relative_to(ROOT).as_posix(),
                completion_sha256=file_hash(root/"complete.json"), archive_agreement=agreement,
                tables={k: file_hash(DOC/k) for k in files}, figure_sha256=file_hash(plot), audit_code=file_hash(__file__),
                labels="".join(map(str, labels)), decisions=decisions))
    print("verified", len(images), "image rows,", len(guides), "guide rows, archive agreement", agreement)


if __name__ == "__main__":
    audit()
