"""Fixed summary, unselected strip and signed intensity changes for the exploratory comparison."""

import numpy as np
from PIL import Image, ImageDraw

from cifar_luma_score import prepare, pilot, independent, generate, read, c, SPECS, DOC, ds, torch, lm
from cifar_luma_archive import read_scores
from cifar_align_examples import display, LABELS
from cifar_channels_plot import caption, NAVY, MUTED, TEAL, RUST, PAPER

NAMES = ("原图", "受扰输入", "底图 V", "半幅纹理", "半幅边缘", "二者组合", "简单平均", "简单平均加边缘")
TAGS = (
    "clean",
    "raw",
    "adaptive_base",
    "adaptive_half",
    "adaptive_edge_half",
    "adaptive_blend",
    "adaptive_plain",
    "adaptive_plain_sharp",
)


def choose(info, rows, clean):
    y = np.asarray(info["labels"])
    a = np.asarray(rows["adaptive_blend"]["pred"]) == y
    b = np.asarray(rows["adaptive_plain"]["pred"]) == y
    start = np.asarray(clean["pred"]) == y
    return [int(np.flatnonzero(match & start)[0]) for match in (a & ~b, b & ~a)]


def grid(info, images, rows, ids, selected):
    cell = 160 if selected else 128
    pad, gap = 44, 24
    stride = cell + (108 if selected else 48)
    width = pad * 2 + 8 * (cell + gap) - gap
    height = 183 + stride * len(ids) + 74
    im = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(im)
    caption(
        d,
        pad,
        46,
        "同一对处理方法，判读会向两个方向翻转" if selected else "按原顺序展示前十张",
        31,
        NAVY,
        True,
    )
    caption(
        d,
        pad,
        96,
        "CIFAR-10  /  PGD-100 CE  /  局部自适应融合  /  对照来自同一张原图和同一随机场",
        20,
        MUTED,
    )
    for j, title in enumerate(NAMES):
        caption(
            d, pad + j * (cell + gap) + cell / 2, 147, title, 20 if selected else 16, NAVY, True, "mm"
        )
    for line, index in enumerate(ids):
        y = 183 + line * stride
        true = info["labels"][index]
        if selected:
            note = "简单平均判错，组合后判对" if not line else "简单平均判对，组合后判错"
            caption(
                d,
                pad,
                y + 11,
                info["ids"][index].split("/")[-1] + "    " + note,
                20,
                TEAL if not line else RUST,
                True,
            )
            y += 43
        for j, k in enumerate(TAGS):
            x = pad + j * (cell + gap)
            im.paste(display(images[k][index], cell), (x, y))
            pred = rows[k]["pred"][index] if j else true
            label = f'{LABELS[pred]}   {rows[k]["rmse"][index]:.2f}' if j else LABELS[true]
            caption(
                d,
                x + cell / 2,
                y + cell + 21,
                label,
                18 if selected else 16,
                NAVY if not j else TEAL if pred == true else RUST,
                False,
                "mm",
            )
    caption(
        d,
        pad,
        height - 44,
        "原图下方给出真类，其余标出预测和 RMSE。半幅纹理和半幅边缘分别加入 V，组合为两项同时加入 V。",
        18 if selected else 17,
        MUTED,
    )
    im.save(DOC / ("examples.png" if selected else "first10.png"))


def residuals(info, images, ids):
    cell, gap, pad = 192, 30, 44
    im = Image.new("RGB", (pad * 2 + 6 * (cell + gap) - gap, 765), PAPER)
    d = ImageDraw.Draw(im)
    caption(d, pad, 44, "真实误差与两类补充量的空间位置", 30, NAVY, True)
    caption(
        d,
        pad,
        96,
        "左一为底图，其余均显示相对底图 V 的变化或残差。中灰代表 0，亮于中灰表示正值。",
        20,
        MUTED,
    )
    for j, title in enumerate(("底图 V", "原图减 V", "半幅纹理", "半幅边缘", "组合减 V", "原图减组合")):
        caption(d, pad + j * (cell + gap) + cell / 2, 153, title, 21, NAVY, True, "mm")
    for line, i in enumerate(ids):
        y = 198 + line * (cell + 62)
        caption(d, pad, y, info["ids"][i].split("/")[-1], 18, NAVY, True)
        v = images["adaptive_base"][i]
        x = images["clean"][i]
        out = images["adaptive_blend"][i]
        steps = [
            v,
            x - v,
            images["adaptive_half"][i] - v,
            images["adaptive_edge_half"][i] - v,
            out - v,
            x - out,
        ]
        for j, term in enumerate(steps):
            im.paste(display(term if not j else 0.5 + 10 * term, cell), (pad + j * (cell + gap), y + 25))
    caption(
        d, pad, 722, "差图统一放大 10 倍后裁剪显示，原图只用于评估。每列图像均以最近邻放大。", 19, MUTED
    )
    im.save(DOC / "steps.png")


@torch.no_grad()
def run():
    case = "colour"
    info, get, pur, net, z = prepare(case, ds.cp.only_device(), specs=SPECS)
    ref, extra = read_scores(DOC / f"{case}.npz")
    prev, prior = read(DOC.parent / f"{case}.json.gz")
    assert (
        ref["images"] == prev["images"] == info["images"]
        and ref["field"] == prev["field"] == info["field"]
    )
    key = info["routes"][1]
    assert key == "pgd_ce_exact"
    pack = get(1)
    obs = pilot(pur, pack, z, info, 1)
    noise, _ = independent(info, z)
    images = generate(pur, pack, z, obs, noise, info["sigma_top"])
    images.update(raw=pack["raw"], clean=get(0)["raw"])
    rows = {**prior[key]["views"], **extra[key]["views"]}
    for name in TAGS[1:]:
        pred = torch.cat([net(piece).argmax(1) for piece in images[name].split(c.BATCH)])
        assert pred.tolist() == rows[name]["pred"]
        rmse = 255 * lm.m.rms(images[name] - images["clean"]).flatten()
        np.testing.assert_allclose(rmse.tolist(), rows[name]["rmse"], atol=5.0e-6, rtol=0.0)
    ids = choose(info, rows, prior["clean"]["views"]["raw"])
    grid(info, images, rows, ids, True)
    grid(info, images, rows, list(range(10)), False)
    residuals(info, images, ids)
    print(
        "first flip of each kind",
        [
            (info["ids"][i], [(k, rows[k]["pred"][i], round(rows[k]["rmse"][i], 3)) for k in TAGS[1:]])
            for i in ids
        ],
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    c.seed_everything(501010)
    with c.evaluation_arithmetic("strict_fp32"), c.sdpa_kernel(c.SDPBackend.MATH):
        run()
