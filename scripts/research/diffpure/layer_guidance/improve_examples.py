"""Illustrate fixed PGD outcomes by choosing the median edit RMS in each displayed group."""
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch

from experiment import evaluation, init, restore, source, write_rows
from improve_bank import DEST, cg, restore_selected, t


def font(size):
    for path in ("C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK")


@torch.no_grad()
def main(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device, .04)
    spec = source()
    refs = restore(spec, device)
    banks, choice = restore_selected(spec)
    model = cg.Continuous(refs.base, t.TemplateClassifier(banks[choice]), refs.centroids).to(device)
    data = evaluation(spec)
    classes = spec["classifier"]["classes"]
    groups = defaultdict(list)
    with (DEST / "fixed_images.csv").open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["route"] == "pgd":
                groups[tuple(r[k] == r["label"] for k in ("ddim", "selected", "selected_new"))].append(r)
    counts = [dict(ddim=int(a), bank=int(b), continuous=int(c), n=len(v))
              for (a, b, c), v in sorted(groups.items())]
    if sum(r["n"] for r in counts) != len(data["ids"]):
        raise ValueError("Incomplete fixed replay")
    write_rows(DEST / "pgd_groups.csv", counts)
    canvas = Image.new("RGB", (1480, 1160), "#f3f6fa")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, msg, size=22, color="#19304a", anchor="lm"):
        draw.text((x, y), msg, font=font(size), fill=color, anchor=anchor)

    label(35, 44, "深层引导何时会跟随错误模板？", 36)
    label(35, 96, "MSTAR SOC    /    固定 PGD-20    /    每组按改图 RMS 排序，展示中间一张", 22)
    titles = ["干净原图", "受扰输入", "DDIM 终点", "连续引导后", "引导改动 ×20"]
    for k, title in enumerate(titles):
        label(474+218*k, 150, title, 23, anchor="mm")
    details = []
    for line, (key, title) in enumerate([((0, 1, 1), "正确模板救回错误"),
                                         ((1, 0, 0), "错误模板带偏判断"),
                                         ((1, 0, 1), "保留正确判断"),
                                         ((1, 1, 0), "两者都对却改错")]):
        group = sorted(groups[key], key=lambda r: (float(r["selected_new_rms"]), r["sample"]))
        r = group[len(group)//2]
        i = data["ids"].index(r["sample"])
        j = i // 32 * 32
        clean, x, z = (data[k][j:j+32].to(device) for k in ("raw", "raw_pgd", "pgd"))
        chunk = model.edit(x, z)
        clean, x, z, out = (v[i-j:i-j+1] for v in (clean, x, z, chunk))
        pred = [int(net(v).argmax(1)) for net, v in ((refs.base,z), (model.bank,x), (refs.base,out))]
        if pred != [int(r[k]) for k in ("ddim", "selected", "selected_new")]:
            raise ValueError("Replay and archived predictions differ")
        diff = (out-z)*255
        rms = float(diff.square().mean().sqrt())
        print(r["sample"], rms, float(r["selected_new_rms"]))
        if device != "cpu" and abs(rms - float(r["selected_new_rms"])) > 1e-5:
            raise ValueError("Image mismatch")
        details.append(dict(group=title, n=len(group), sample=r["sample"], label=r["label"],
                            ddim=pred[0], bank=pred[1], continuous=pred[2], rms=rms,
                            linf=float(diff.abs().max())))
        y = 176 + 232*line
        draw.rounded_rectangle((24,y,1455,y+219), radius=13, fill="white")
        label(44, y+33, title, 26)
        label(44, y+77, f"该组 {len(group)} / 2425 张", 21)
        label(44, y+116, "真值    "+classes[int(r["label"])], 21)
        label(44, y+154, "模板    "+classes[pred[1]], 21)
        label(44, y+193, Path(r["sample"]).name, 18, "#597187")
        captions = ["真值 "+classes[int(r["label"])], "固定 PGD", classes[pred[0]], classes[pred[2]],
                    f"RMS   {rms:.2f}"]
        for k, v in enumerate([clean, x, z, out, .5+20*(out-z)]):
            im = Image.fromarray((v[0,0].clamp(0,1)*255).round().byte().cpu().numpy())
            canvas.paste(im.resize((168,168), Image.Resampling.NEAREST), (390+218*k, y+9))
            color = "#19304a"
            if k in (2,3):
                color = "#02735b" if key[0 if k==2 else 2] else "#b64020"
            label(474+218*k, y+196, captions[k], 20, color, "mm")
    label(35, 1128, "末列为引导后减去 DDIM 终点，中灰表示未变。RMS 按原始灰度级计算。预测由同一个冻结的 ResNet-18 给出。", 20)
    write_rows(DEST / "examples.csv", details)
    canvas.save(DEST / "examples.png")


if __name__ == "__main__":
    main(sys.argv[1])
