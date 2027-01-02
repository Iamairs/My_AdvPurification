"""Show both outcomes on common examples and an unselected ten-image strip."""

import os
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw

from cifar_align_score import c, SPECS, DOC, f, prepare, pilot, independent, generate, read, ds, torch

LABELS = "飞机 汽车 鸟 猫 鹿 狗 蛙 马 船 卡车".split()
INK = "#172F48"
MUTED = "#4C6173"
GOOD = "#006D60"
BAD = "#AD4227"
BG = "#F2F5F7"
FONT = Path(os.environ.get("CIFAR_FONT", "C:/Windows/Fonts/msyh.ttc"))
BOLD = Path(os.environ.get("CIFAR_BOLD", "C:/Windows/Fonts/msyhbd.ttc"))


def title(draw, xy, text, size=20, color=INK, bold=False, anchor="la"):
    draw.text(
        xy, text, font=ImageFont.truetype(str(BOLD if bold else FONT), size), fill=color, anchor=anchor
    )


def display(a, side):
    arr = (a.detach().cpu().permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()
    return Image.fromarray(arr).resize((side, side), Image.Resampling.NEAREST)


def select(meta, pack, key):
    v = pack[key]["views"]
    y = meta["labels"]
    chosen = []
    for success in [True, False]:
        for i, label in enumerate(y):

            def ok(tag):
                return v[tag]["pred"][i] == label

            def better(tag):
                return v[tag]["rmse"][i] < v["raw"]["rmse"][i]

            if pack["clean"]["views"]["raw"]["pred"][i] != label or ok("raw"):
                continue
            if all(
                ok(n + "_new")
                and ok(n + "_fix") == success
                and v[n + "_new"]["rmse"][i] > v[n + "_fix"]["rmse"][i]
                and (not success or (better(n + "_fix") and not better(n + "_new")))
                for n in f.METHODS
            ):
                chosen.append(i)
                break
    if len(chosen) != 2:
        raise ValueError("No matching examples")
    return chosen


def grid(clean, views, info, pack, key, ids, selected):
    cell = 160 if selected else 96
    pad = 36
    gap = 20 if selected else 14
    labels = ["原图", "受扰输入", "补方差 ①", "补方差 ②", "自适应 ①", "自适应 ②", "中段 ①", "中段 ②"]
    methods = ["clean", "raw", *(k + t for k in f.METHODS for t in ("_new", "_fix"))]
    width = pad * 2 + 8 * (cell + gap) - gap
    stride = cell + (105 if selected else 45)
    top = 149 if selected else 123
    height = top + len(ids) * stride + 55
    im = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(im)
    title(
        draw,
        (pad, 18),
        "同一轮校正，分类结果有两种走向" if selected else "按原顺序展示前十张",
        27 if selected else 22,
        bold=True,
    )
    title(
        draw,
        (pad, 62 if selected else 55),
        "CIFAR-10   /   PGD-100 CE   /   ① 第一轮双路重建     ② 加入局部亮度与对比度校正",
        18 if selected else 15,
        MUTED,
    )
    for j, label in enumerate(labels):
        title(
            draw,
            (pad + cell // 2 + j * (cell + gap), top - 42 if selected else top - 33),
            label,
            20 if selected else 16,
            INK,
            True,
            "ma",
        )
    v = pack[key]["views"]
    for row, i in enumerate(ids):
        y = top + row * stride
        target = info["labels"][i]
        if selected:
            note = (
                "三法都判对，误差降至受扰输入以下"
                if row == 0
                else "三法的误差都变小了，预测却从正确变成错误"
            )
            title(
                draw,
                (pad, y),
                info["ids"][i].split("/")[-1] + "    " + note,
                18,
                GOOD if row == 0 else BAD,
                True,
            )
            y += 38
        for j, k in enumerate(methods):
            x = pad + j * (cell + gap)
            im.paste(display(clean[i] if not j else views[k][i], cell), (x, y))
            pred = target if not j else v[k]["pred"][i]
            val = LABELS[pred] if not j else f'{LABELS[pred]}   {v[k]["rmse"][i]:.2f}'
            title(
                draw,
                (x + cell // 2, y + cell + 7),
                val,
                19 if selected else 14,
                INK if not j else GOOD if pred == target else BAD,
                False,
                "ma",
            )
    title(
        draw,
        (pad, height - 42),
        "原图下方为真类，其余为 ResNet-18 预测和 RMSE（0–255）。绿色判对，红色判错。",
        17 if selected else 14,
        MUTED,
    )
    im.save(DOC / ("examples.png" if selected else "first10.png"))


def differences(clean, views, info, ids):
    cell = 128
    pad, gap = 32, 20
    names = ["原图", "受扰图", "应修正的误差", "实际修正量", "错位对照", "修正后剩余误差"]
    width = pad * 2 + len(names) * (cell + gap) - gap
    im = Image.new("RGB", (width, 605), BG)
    draw = ImageDraw.Draw(im)
    title(draw, (pad, 16), "中段纹理重建   /   局部校正的方向", 24, bold=True)
    title(draw, (pad, 58), "后四列均以灰色为零，采用同一倍率 ×8。亮暗分别表示该通道增减。", 16, MUTED)
    for j, label in enumerate(names):
        title(draw, (pad + cell // 2 + j * (cell + gap), 103), label, 16, INK, True, "ma")
    for row, i in enumerate(ids):
        y = 142 + row * 209
        x = clean[i]
        a = views["raw"][i]
        q = views["middle_new"][i]
        b = views["middle_fix"][i]
        shift = views["middle_shift"][i]
        target, change = x - q, b - q
        cosine = float(torch.nn.functional.cosine_similarity(target.flatten(), change.flatten(), dim=0))
        for j, v in enumerate([x, a, target, change, shift - q, x - b]):
            pos = pad + j * (cell + gap)
            im.paste(display(v if j < 2 else 0.5 + 8 * v, cell), (pos, y))
        title(
            draw,
            (pad, y + cell + 13),
            f'{info["ids"][i]}     修正余弦 {cosine:.3f}     RMSE {float(255*target.square().mean().sqrt()):.2f} → {float(255*(x-b).square().mean().sqrt()):.2f}',
            17,
            bold=True,
        )
    title(
        draw,
        (pad, 560),
        "应修正的误差与剩余误差由原图离线计算。方法推理只接收当前输入和噪声场。",
        16,
        MUTED,
    )
    im.save(DOC / "directions.png")


@torch.no_grad()
def run():
    device = ds.cp.only_device()
    info, get, pur, net, z = prepare("audit", device, specs=SPECS)
    old, pack = read(DOC / "audit.json.gz")
    noise, meta = independent(info, z)
    assert old["alignment"]["independent"] == meta and old["images"] == info["images"]
    key = info["routes"][1]
    obs = pilot(pur, get(1), z, info, 1)
    views = generate(pur, get(1), z, obs, noise, info["sigma_top"])
    x = get(0)["raw"]
    for k, out in views.items():
        scores = pack[key]["views"][k]
        pred = torch.cat([net(piece).argmax(1) for piece in out.split(c.BATCH)])
        assert pred.tolist() == scores["pred"]
        torch.testing.assert_close(
            255 * (out - x).square().mean((1, 2, 3)).sqrt(), torch.tensor(scores["rmse"], device=device)
        )
    picked = select(info, pack, key)
    print("Selected", picked, [info["ids"][i] for i in picked])
    grid(x, views, info, pack, key, picked, True)
    grid(x, views, info, pack, key, range(10), False)
    differences(x, views, info, picked)


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(401010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        run()
