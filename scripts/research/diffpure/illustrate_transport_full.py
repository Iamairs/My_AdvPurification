"""Reconstruct median examples from unquantized predictions, and audit clean edits."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from collect_transport_full import DEFAULT, read, resolve_path
from fit_transport_full import load_batch, load_models
from report_transport_full import DOCS, table, write
from score_transport_full import variants


def audits(out, spec, data, dest):
    ids = spec["ids"]["test"]
    cuts = read(out / "test.json")["thresholds"]
    rows = []
    for route in ("clean", "pgd", "autoattack"):
        score = np.array([float(data[route, "ddim"][sid]["residual_score"]) for sid in ids])
        for name, lo in zip(("p90", "p95"), cuts[:2]):
            gate = np.clip((score-lo)/(cuts[2]-lo), 0, 1)
            rows.append(dict(route=route, gate=name, n=len(ids), threshold=lo, saturation=cuts[2],
                             active=int((gate>0).sum()), saturated=int((gate==1).sum()),
                             mean_gain=round(gate.mean(), 5)))
    write(dest / "gates.csv", rows)
    rows = []
    for label, cls in enumerate(spec["classifier"]["classes"]):
        group = [s for s in ids if s.split("/")[1] == cls]
        for route in ("clean", "pgd", "autoattack"):
            for method in ("ddim", "residual", "full", "p95"):
                hit, base = [np.array([int(data[route, k][sid]["correct"]) for sid in group])
                             for k in (method, "ddim")]
                rows.append(dict(label=label, name=cls, route=route, method=method, n=len(hit),
                                 correct=int(hit.sum()), accuracy=round(100*hit.mean(), 3),
                                 saved=int((hit>base).sum()), harmed=int((hit<base).sum())))
    write(dest / "classes.csv", rows)


def select(data, ids):
    for route, flags, label in (
        ("pgd", (0, 1, 1), "PGD · 均救回"),
        ("autoattack", (0, 1, 0), "AA · 仅残差救回"),
        ("pgd", (0, 0, 1), "PGD · 仅传输救回"),
        ("clean", (1, 0, 0), "干净 · 均改错"),
        ("autoattack", (0, 0, 0), "AA · 仍判错"),
    ):
        candidates = [sid for sid in ids[200:]
                      if tuple(int(data[route, m][sid]["correct"]) for m in ("ddim", "residual", "full")) == flags]
        candidates.sort(key=lambda sid: (float(data[route, "residual"][sid]["edit"]), sid))
        yield route, candidates[len(candidates)//2], label, len(candidates)


def render(value, signed):
    a = value.squeeze().cpu().numpy()
    if signed:
        p = np.clip(a*255/10, -1, 1)[..., None]
        color = np.where(p > 0, [192, 64, 33], [25, 94, 169])
        a = (1-np.abs(p))*249 + np.abs(p)*color
    else:
        a = a*255
    return Image.fromarray(np.round(a).astype(np.uint8)).resize((164, 164), Image.Resampling.NEAREST)


@torch.no_grad()
def illustrate(out, spec, data, dest, font):
    ids = spec["ids"]["test"]
    classes = spec["classifier"]["classes"]
    models = load_models(out, spec, "cpu")
    img = Image.new("RGB", (1500, 1320), "#f0f4f7")
    draw = ImageDraw.Draw(img)
    navy = "#15364a"
    fonts = {k: ImageFont.truetype(font, k) for k in (17, 19, 21, 32)}

    def text(x, y, words, size=19, color=navy):
        draw.text((x, y), words, font=fonts[size], fill=color, anchor="lm")

    text(30, 41, "干净响应校正  /  同一 DDIM 终点上的五类结果", 32)
    text(30, 86, "灰度图共用 0–255 范围。变化图显示校正后减去 DDIM 的像素值，蓝为变暗，红为变亮，白为零，±10 灰度级饱和。", 19)
    for k, title in enumerate(("干净参考", "实际输入", "DDIM", "显式残差", "残差变化", "五档传输", "传输变化")):
        text(244+k*178, 136, title, 21)
    cuts = read(out / "test.json")["thresholds"]
    records = []
    for row, (route, sid, label, n) in enumerate(select(data, ids)):
        idx = ids.index(sid)
        j, i = divmod(idx, 10)
        batch = load_batch(out / "test" / f"{j*10:04d}.pt", ids[j*10:j*10+10])
        images, _ = variants(models, batch["views"][route], cuts, "cpu", torch.Generator().manual_seed(0))
        actual = sid.split("/")[1]
        y = 160 + 219*row
        draw.rounded_rectangle((16, y, 1484, y+212), radius=10, fill="white")
        text(32, y+35, label, 21)
        text(32, y+83, "真值  "+actual)
        text(32, y+120, Path(sid).stem, 17)
        text(32, y+170, f"组内共 {n} 张", 17, "#557184")
        for col, key in enumerate(("ref", "raw", "ddim", "residual", "residual", "full", "full")):
            x = 244 + col*178
            value = batch["views"]["clean"]["x"][i] if key == "ref" else images[key][i]
            signed = col in (4, 6)
            if signed:
                value = value-images["ddim"][i]
            img.paste(render(value, signed), (x, y+9))
            if key == "ref":
                text(x, y+192, "仅离线对照", 17)
            else:
                rec = data[route, key][sid]
                pred = classes[int(rec["prediction"])]
                if signed:
                    edit = float(rec["edit"])
                    if abs(float(value.square().mean().sqrt())*255-edit) > .01:
                        raise ValueError("Reconstruction differs from cached edit")
                    text(x, y+192, f"RMS {edit:.2f}", 17)
                else:
                    text(x, y+192, pred, 19, "#06744c" if actual == pred else "#b13220")
        records.append(dict(sample=sid, route=route, outcome=label, count=n))
    text(30, 1285, "按结果分组后，取显式残差修改 RMS 的中位样本。图下为 ResNet-18 预测，绿色正确，红色错误。", 19)
    img.save(dest / "examples.png")
    write(dest / "examples.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--dest", default=DOCS)
    parser.add_argument("--font", default="C:/Windows/Fonts/msyh.ttc")
    args = parser.parse_args()
    torch.set_num_threads(3)
    out, dest = resolve_path(args.output), resolve_path(args.dest)
    dest.mkdir(exist_ok=True, parents=True)
    spec = read(out / "protocol.json")
    data = table(out, "test")
    audits(out, spec, data, dest)
    illustrate(out, spec, data, dest, args.font)
