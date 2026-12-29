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
from advpur.research.diffpure.mstar_linear import comparison, sampled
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


def guide_transitions(views, raw, shared, labels, classes):
    """On the same chips, measure how often a correct base follows an incorrect reference."""
    rows = []
    for route in comparison.ROUTES:
        primary = {v: shared[v][route]["resnet18"] for v in ("reference", "unguided", "final")}
        control = dict(input=raw[route]["resnet18"], reference=primary["reference"], unguided=primary["unguided"],
                       resnet_guided=primary["final"], matched=primary["final"], matched_by_resnet=primary["final"])
        for key, data in {"resnet18": control, **{k: v[route] for k, v in views.items()}}.items():
            predictions = {k: np.asarray(data[k]) for k in comparison.DECISIONS}
            ok = {k: v == labels for k, v in predictions.items()}
            follows = predictions["reference"] == predictions["matched"]
            vulnerable = ok["unguided"] & ~ok["reference"]
            opportunity = ~ok["unguided"] & ok["reference"]
            for i, label in enumerate([*classes, "all"]):
                mask = labels == i if i < len(classes) else np.ones(len(labels), dtype=bool)
                row = dict(guide=key, input=route, category=label, n=int(mask.sum()))
                counts = dict(**ok, same_label=follows, base_right_ref_wrong=vulnerable,
                              lost_despite_correct_base=vulnerable & ~ok["matched"],
                              base_wrong_ref_right=opportunity, recovered_with_correct_ref=opportunity & ok["matched"],
                              gain_vs_resnet=ok["matched"] & ~ok["resnet_guided"],
                              loss_vs_resnet=~ok["matched"] & ok["resnet_guided"])
                row.update({k+"_count": int((mask & hit).sum()) for k, hit in counts.items()})
                rows.append(row)
    return rows


def fonts():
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

    return chinese, font


def guide_figure(rows, destination):
    """Both panels compare the exact same two images for each row, changing only the reader."""
    chinese, font = fonts()
    canvas = Image.new("RGB", (1336, 555), "#f7f9fb")
    draw = ImageDraw.Draw(canvas)
    dark, gray, green, red = "#142e42", "#51667c", "#007962", "#b33c22"
    title = "更换引导分类器后，同一批图由谁判得更准？" if chinese else "Who benefits from a matched feature guide?"
    draw.text((34, 24), title, fill=dark, font=font(31))
    line = ("PGD-20  ·  同一批 200 张  ·  空心点为 ResNet-18 引导，实心点为各行分类器自身引导"
            if chinese else "PGD-20   /   200 paired chips   /   hollow = ResNet-18 guide, solid = row-specific guide")
    draw.text((35, 82), line, fill=gray, font=font(19))
    names = {"mobilenet_v1": "MobileNet-v1", "vgg19": "VGG-19", "vit_tiny_patch16": "ViT-Tiny/16"}
    data = {r["classifier"]: r for r in rows if r["input"] == sampled.PGD}
    panels = [("resnet_guided_correct", "matched_correct"),
              ("resnet_guided_by_resnet_correct", "matched_by_resnet_correct")]
    low = min(int(r[k]) for r in data.values() for pair in panels for k in pair)
    tick = min(40, max(5, (200-low+29)//30*5))
    left_count = max(0, 200-6*tick)

    def position(n):
        return left+round(360*(n-left_count)/(200-left_count))

    for j, keys in enumerate(panels):
        left = 238+555*j
        label = (("各行分类器读取", "ResNet-18 读取") if chinese else ("Row classifier", "ResNet-18"))[j]
        draw.text((left, 144), label, fill=dark, font=font(21))
        for count in range(200, left_count-1, -tick):
            x = position(count)
            draw.line((x, 199, x, 456), fill="#dbe3eb", width=1)
            draw.text((x, 478), str(count), fill=gray, font=font(16), anchor="mm")
        for i, (key, name) in enumerate(names.items()):
            y = 237+89*i
            if not j:
                draw.text((35, y), name, fill=dark, font=font(21), anchor="lm")
            a, b = (int(data[key][k]) for k in keys)
            if not (0 <= min(a, b) <= max(a, b) <= 200) or int(data[key]["n"]) != 200:
                raise ValueError("Expected correct counts on the matched 200-chip sample")
            start, end = position(a), position(b)
            color = green if b >= a else red
            draw.line((start, y, end, y), fill=color, width=4)
            for loc, value, fill, textcolor, offset in ((start, a, "white", gray, -26), (end, b, color, color, 25)):
                draw.ellipse((loc-7, y-7, loc+7, y+7), fill=fill, outline=textcolor, width=3)
                draw.text((loc, y+offset), str(value), fill=textcolor, font=font(17), anchor="mm")
            draw.text((left+420, y), f"{b-a:+d}", fill=color, font=font(22), anchor="mm")
    note = ("横轴为判对张数。右侧数字为净增减。所有攻击只针对原始 ResNet-18 分类器。"
            if chinese else "Correct chips along the axis. Signed count change at right. All attacks targeted ResNet-18.")
    draw.text((35, 512), note, fill=gray, font=font(17))
    canvas.save(destination, optimize=True)


def preview(root, summary, records, destination):
    """Use only preselected 8-bit thumbnails. Classification was performed on the float images."""
    chinese, font = fonts()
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
    controls = root/"shared/specialists.json"
    if file_hash(controls) != read_json(root/"shared/validation.json")["specialists"]:
        raise ValueError("Changed specialist records")
    guides = guide_transitions(read_json(controls)["results"], raw, records["shared"]["results"],
                               labels, summary["dataset"]["classes"])
    for path, values in [("paired.csv", rows), ("guide_transitions.csv", guides)]:
        with (DOC/"results"/path).open("w", newline="", encoding="utf-8") as stream:
            fields = list(dict.fromkeys(k for row in values for k in row))
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    (DOC/"figures").mkdir(exist_ok=True)
    preview(root, summary, records, DOC/"figures/pgd200.png")
    if file_hash(DOC/"results/specialist_metrics.csv") != summary["specialist_csv"]:
        raise ValueError("Changed paired controls")
    with (DOC/"results/specialist_metrics.csv").open("r", newline="", encoding="utf-8") as stream:
        guide_figure(list(csv.DictReader(stream)), DOC/"figures/guides.png")
    print("paired rows", len(rows), "examples", len(summary["examples"]))


if __name__ == "__main__":
    describe()
