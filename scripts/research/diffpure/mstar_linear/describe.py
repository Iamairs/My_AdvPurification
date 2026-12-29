"""Pair saved decisions and fidelity scores without another inference or access to attack tensors."""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import file_hash, json_hash
from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear import sampled
from advpur.research.diffpure.mstar_linear.resources import read_json

DOC = ROOT/"docs/research/diffpure/mstar_linear"
READERS = ("resnet18", "mobilenet_v1")


def paired(name, route, results, raw, labels):
    """Count paired changes on the full cohort and on a fixed joint-failure subset."""
    def correct(record):
        return np.stack([np.asarray(record[k]) == labels for k in READERS])

    original = correct(raw["clean"]).all(0)
    before = correct(raw[route])
    failed = original & ~before.any(0)
    final = results["final"][route]
    after = correct(final)
    joint = after.all(0)
    closer = []
    row = dict(name=name, input=route, n=len(labels), clean_both=int(original.sum()), input_both=int(before.all(0).sum()),
               final_both=int(joint.sum()), joint_failure=int(failed.sum()), joint_recovery=int((failed & joint).sum()))
    for key in ("rmse", "ssim", "bright_iou", "edge_cos"):
        delta = np.asarray(final[key])-np.asarray(raw[route][key])
        improved = delta < 0 if key == "rmse" else delta > 0
        closer.append(improved)
        row["improved_"+key] = int(improved.sum())
    all_four = np.stack(closer).all(0)
    row.update(improved_all=int(all_four.sum()), recovered_and_improved_all=int((failed & joint & all_four).sum()))
    if "reference" in results:
        reference = np.asarray(results["reference"][route]["resnet18"]) == labels
        row.update(reference_only=int((reference & ~after[0]).sum()), final_only=int((~reference & after[0]).sum()))
        initial = correct(results["unguided"][route])
        for i, key in enumerate(READERS):
            row[key+"_correction_gain"] = int((~initial[i] & after[i]).sum())
            row[key+"_correction_loss"] = int((initial[i] & ~after[i]).sum())
    return row


def preview(root, summary, records, destination):
    """Use only preselected 8-bit thumbnails. Classification was performed on the float images."""
    for fontfile in ("msyh.ttc", "NotoSansCJK-Regular.ttc", "simhei.ttf", "DejaVuSans.ttf"):
        try:
            ImageFont.truetype(fontfile, 13)
            break
        except OSError:
            continue
    else:
        fontfile = None
    chinese = fontfile not in (None, "DejaVuSans.ttf")

    def font(size):
        return ImageFont.truetype(fontfile, size) if fontfile else ImageFont.load_default(size=size)

    pgd = sampled.PGD
    columns = [("input", "clean", "原图" if chinese else "Clean"), ("input", pgd, "PGD-20"),
               ("native", pgd, "DiffPure"), ("shared", pgd, "Shared"), ("b0", pgd, "B0"),
               ("d1", pgd, "D1"), ("direct75_120", pgd, "Direct75 / 120"), ("direct75_20", pgd, "Direct75 / 20")]
    examples = summary["examples"]
    classes = summary["dataset"]["classes"]
    first = records["input"]
    ids = [first["ids"].index(sid) for sid in examples]
    labels = first["labels"]
    if len(ids) != 10 or len({labels[i] for i in ids}) != 10:
        raise ValueError("Expected one preselected example per class")
    # The source strip rows follow the original record indices, even when the display is sorted by class.
    rows = sorted(enumerate(ids), key=lambda pair: labels[pair[1]])
    canvas = Image.new("RGB", (1312, 1784), "#f6f8fa")
    draw = ImageDraw.Draw(canvas)
    dark, muted, blue, wrong = "#152b3e", "#50667a", "#07685d", "#b53618"
    title = "线性 MSTAR   /   PGD-20 同图净化对照" if chinese else "Linear MSTAR   /   PGD-20 paired examples"
    subtitle = ("每类预选一张    ·    预测顺序为 ResNet-18 / MobileNet-v1    ·    绿色为正确，红色为误判"
                if chinese else "One per class    /    ResNet-18 then MobileNet-v1    /    green correct, red incorrect")
    draw.text((26, 18), title, font=font(29), fill=dark)
    draw.text((27, 68), subtitle, font=font(17), fill=muted)
    draw.text((28, 116), "真值" if chinese else "Class", font=font(17), fill=dark)
    for row, (_, idx) in enumerate(rows):
        top = 152+row*162
        draw.text((26, top+42), classes[labels[idx]], font=font(19), fill=dark)
        draw.text((26, top+71), Path(first["ids"][idx]).stem, font=font(13), fill=muted)
    for j, (name, route, title) in enumerate(columns):
        left = 146+j*145
        draw.text((left+64, 126), title, font=font(16), fill=dark, anchor="mm")
        column = summary["checked"][name]["routes"].index(route)
        pred = records[name]["results"]["input" if name == "input" else "final"][route]
        with Image.open(root/name/"examples.png") as im:
            if im.size != (128*len(summary["checked"][name]["routes"]), 128*len(ids)):
                raise ValueError("Unexpected preview layout")
            for row, (pos, idx) in enumerate(rows):
                top = 152+row*162
                tile = im.crop((column*128, pos*128, (column+1)*128, (pos+1)*128))
                canvas.paste(tile, (left, top))
                for k, key in enumerate(READERS):
                    value = pred[key][idx]
                    draw.text((left+31+66*k, top+141), classes[value], font=font(13),
                              fill=blue if value == labels[idx] else wrong, anchor="mm")
                draw.text((left+64, top+141), "/", font=font(12), fill=muted, anchor="mm")
    canvas.save(destination, optimize=True)


def describe():
    summary = read_json(DOC/"results/sample200.json")
    root = resolve_path(summary["output"])
    records = {}
    for name in sampled.MODELS:
        folder = root/name
        meta = read_json(folder/"validation.json")
        if (file_hash(folder/"validation.json") != summary["results"][name]
                or file_hash(folder/"sample_metrics.json") != meta["records"]
                or file_hash(folder/"examples.png") != meta["preview"]):
            raise ValueError(f"Changed sampled results for {name}")
        record = read_json(folder/"sample_metrics.json")
        if (json_hash(record["ids"]) != summary["dataset"]["sample_ids_sha256"]
                or json_hash(record["labels"]) != meta["labels_sha256"]
                or (name != "input" and record["labels"] != records["input"]["labels"])):
            raise ValueError("Different cohort")
        records[name] = record
    labels = np.asarray(records["input"]["labels"])
    raw = records["input"]["results"]["input"]
    rows = [paired(name, route, record["results"], raw, labels) for name, record in records.items()
            if name != "input" for route in sampled.routes(name)]
    with (DOC/"results/paired.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (DOC/"figures").mkdir(exist_ok=True)
    preview(root, summary, records, DOC/"figures/pgd200.png")
    print("paired rows", len(rows), "examples", len(summary["examples"]))


if __name__ == "__main__":
    describe()
