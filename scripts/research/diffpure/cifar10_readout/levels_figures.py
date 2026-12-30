"""Draw level trajectories and preassigned RGB examples, with CPU classifier replay."""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from figures import ATTACKS, GREEN, INK, LABELS, MUTED, RED, RULE, label, page
from advpur.research.diffpure.cifar10_readout.levels import report as r

DEST = r.DOC/"figures"
COLORS = dict(first="#1263A3", pair="#7950A5", single="#BD641F", target="#14374B",
              ddim="#77818D", guided="#008060", inside="#8546AB", sde="#C15610",
              sde_guided="#1462A7", ref100="#A34473", gen180="#2165B4")
NAMES = dict(first="首步图", pair="双场原特征", single="单场 MLP", target="双场 MLP",
             ddim="DDIM", guided="末图引导", inside="轨迹内引导", sde="经典 DiffPure",
             sde_guided="SDE 末图引导", ref100="固定参考 100", gen180="固定生成 180")


def panel(d, x, y, title, lookup, metric, methods, ticks, *, percent=True):
    d.rounded_rectangle((x, y, x+848, y+554), 18, fill="white", outline=RULE)
    label(d, x+27, y+39, title, 26, bold=True)
    for i, k in enumerate(methods):
        px = x+34+i*(801/len(methods))
        d.line((px, y+92, px+28, y+92), fill=COLORS[k], width=5)
        label(d, px+39, y+92, NAMES[k], 20, COLORS[k], bold=True)
    left, right, top, bottom = x+84, x+810, y+147, y+493
    lo, hi = ticks[0], ticks[-1]
    xs = [left+i*(right-left)/(len(r.LEVELS)-1) for i in range(len(r.LEVELS))]
    def ordinate(v):
        if v < lo-1e-5 or v > hi+1e-5:
            raise ValueError(f"Chart range exceeded in {title}: {v}")
        return bottom-(bottom-top)*(v-lo)/(hi-lo)
    for v in ticks:
        py = ordinate(v)
        d.line((left-5, py, right+8, py), fill=RULE, width=2 if v == 0 else 1)
        label(d, left-13, py, f"{v:g}"+("%" if percent else ""), 18, MUTED, "rm")
    for px, t in zip(xs, r.LEVELS, strict=True):
        label(d, px, bottom+31, t, 19, INK, "mm", t in (100, 180))
    for k in methods:
        coords = [(px, ordinate(lookup[t, k][metric])) for px, t in zip(xs, r.LEVELS, strict=True)]
        d.line(coords, fill=COLORS[k], width=4, joint="curve")
        for px, py in coords:
            d.ellipse((px-5, py-5, px+5, py+5), fill=COLORS[k], outline="white", width=1)


def curves(tables):
    acc, q = [{(row["level"], row["method"]): row for row in tables[name]}
              for name in ("accuracy", "quality")]
    image, d = page(1800, 1370, "CIFAR-10   |   减小加噪档位，能保留多少细节和判别信息？",
                    "同一预训练扩散网络和 ResNet-18。横轴为加噪档位，各档等距排列。每种固定攻击各 200 张，取两次噪声的平均值。")
    output = ("first", "ddim", "guided", "sde")
    panel(d, 36, 147, "受扰图分类准确率", acc, "mean", output, range(0, 101, 20))
    panel(d, 916, 147, "干净图分类准确率", acc, "clean", output, range(60, 101, 10))
    panel(d, 36, 729, "受扰处理结果与干净原图的 SSIM", q, "ssim", output,
          [.4, .5, .6, .7, .8, .9, 1], percent=False)
    panel(d, 916, 729, "处理后干净、受扰两图的像素距离", q, "gap", output, range(0, 13, 2), percent=False)
    label(d, 46, 1325, "右下为同一底图、同一次随机性的配对 RMSE，按 0–255 计。两张输出彼此接近，也可能同时偏离真实原图。", 22, MUTED)
    return image


def ablations(tables):
    acc = {(v["level"], v["method"]): v for v in tables["accuracy"]}
    image, d = page(1800, 1370, "CIFAR-10   |   哪一步改变了受扰准确率？",
                    "各图横轴均为加噪档位，纵轴取三种固定攻击、两次噪声的平均正确率。双场在每次评估内使用一对正负噪声。")
    ticks = range(0, 101, 20)
    panel(d, 36, 147, "首步图直接分类与特征分类", acc, "mean", ("first", "single", "pair", "target"), ticks)
    panel(d, 916, 147, "在 DDIM 轨迹内或结束后引导", acc, "mean", ("ddim", "inside", "guided"), ticks)
    panel(d, 36, 729, "固定一端，改变另一端的档位", acc, "mean", ("gen180", "ref100", "guided"), ticks)
    panel(d, 916, 729, "相同参考用于随机 SDE 和 DDIM", acc, "mean", ("sde", "sde_guided", "guided"), ticks)
    label(d, 46, 1325, "左下蓝线只改变参考，紫线只改变生成起点，绿线让两者同步变化。末图引导都在各自的浮点末图上做同样的 10 次校正。", 22, MUTED)
    return image


def fixed_reference(tables):
    """Rows share the exact semantic input. Bar lengths use a separate full scale per column."""
    a, q = [{(row["level"], row["method"]): row for row in tables[name]}
            for name in ("accuracy", "quality")]
    plans = [(0, "direct")]+[(t, "ref100") for t in r.LEVELS]
    image, d = page(1610, 1185, "参考固定在 100 档，生成从哪里开始？",
                    "同一份 MLP 预测特征，同样的 10 次图像校正。第一行省去 DDIM 生成，直接校正输入图。")
    d.rounded_rectangle((36, 146, 1574, 1066), 15, fill="white", outline=RULE)
    label(d, 68, 202, "生成起点", 23, bold=True)
    columns = [(242, "受扰准确率", "mean", 100, GREEN), (571, "与原图 SSIM", "ssim", 1, COLORS["first"]),
               (900, "与原图 RMSE", "rmse", 20, COLORS["sde"]), (1229, "干净与受扰输出差", "gap", 8, COLORS["inside"])]
    for x, title, _, maximum, color in columns:
        label(d, x, 187, title, 22, color, bold=True)
        label(d, x, 223, f"0 至 {maximum}"+(" %" if maximum == 100 else ""), 18, MUTED)
    for i, (t, k) in enumerate(plans):
        cy = 278+i*68
        if i:
            d.line((60, cy-34, 1548, cy-34), fill=RULE)
        label(d, 68, cy, t if t else "不生成", 22, INK, bold=True)
        for x, _, metric, maximum, color in columns:
            value = (a if metric == "mean" else q)[t, k][metric]
            if not 0 <= value <= maximum:
                raise ValueError("Check the axis maximum for "+metric)
            width = 189*value/maximum
            d.rounded_rectangle((x, cy-9, x+189, cy+9), 5, fill="#EAF0F4")
            d.rounded_rectangle((x, cy-9, x+width, cy+9), 5, fill=color)
            text = f"{value:.2f}%" if maximum == 100 else f"{value:.3f}" if maximum == 1 else f"{value:.2f}"
            label(d, x+291, cy, text, 21, INK, "rm", True)
    label(d, 45, 1107, "SSIM 越高越接近干净原图。两类 RMSE 均按 0–255 计，越小表示两张图越相似。最后一列使用相同前向噪声。", 21, MUTED)
    label(d, 45, 1146, "三种固定攻击各 200 张，两个场取平均。相同分类器负责提供特征并评价校正图，判断正确不能证明图像结构已经恢复。", 21, MUTED)
    return image


def replay(meta, decisions):
    import torch
    from advpur.research.diffpure.cifar10_readout.levels import evaluate as ev, fit
    torch.set_num_threads(3)
    cfg = fit.config()
    test = ev.p.samples(cfg, "test")
    if test.stamp() != meta["training"]["test"] or test.ids != meta["test_ids"]:
        raise ValueError("Wrong CIFAR cohort")
    net, _ = ev.p.classifier(cfg, test, "cpu")
    folder = fit.root(cfg)/"evaluation"
    fixed, _ = ev.fixed_inputs(cfg, net, test, "cpu")
    pixels = {}
    checked = 0
    with torch.no_grad():
        for t in r.LEVELS:
            phases = r.phases(t) + (("direction",) if t in r.CONTROL_LEVELS else ())
            for phase in phases:
                key = r.name(phase, t, "test")
                rec = decisions[key]
                path = folder/(key+".pt")
                if ev.file_hash(path) != rec["files"][path.name]:
                    raise ValueError("Changed example pack")
                data = torch.load(path, map_location="cpu", weights_only=True)
                for route in r.ROUTES:
                    ids = [i for i in range(10) if route == "clean" or r.ROUTES[1+i % 3] == route]
                    raw = data[route]
                    row = rec["routes"][route]
                    if set(raw) != set(row["images"]):
                        raise ValueError("Missing snapshots")
                    if phase == "ddim":
                        torch.testing.assert_close(raw["raw"], fixed[route][ids], atol=0, rtol=0)
                    ev.finite_images(raw, (len(ids), 3, 32, 32))
                    for method, images in raw.items():
                        verified = net(images).argmax(1).tolist()
                        checked += len(verified)
                        for idx, img, pred in zip(ids, images, verified, strict=True):
                            if pred != int(row["pred"][method][idx]):
                                raise ValueError(f"CPU prediction changed: {key} {route} {method} {idx}")
                            rgb = Image.fromarray(img.permute(1, 2, 0).mul(255).round().byte().numpy())
                            if phase == "direction" and method in ("first", "ddim", "ddim_guided"):
                                base = "ref100" if method == "ddim_guided" else method
                                earlier, result = pixels[t, route, base, idx]
                                if pred != result or earlier.tobytes() != rgb.tobytes():
                                    raise ValueError("Repeated anchor snapshot changed")
                                continue
                            pixels[t, route, method, idx] = (rgb, pred)
        path = folder/"endpoint.pt"
        control = decisions["endpoint_test"]
        if ev.file_hash(path) != control["files"][path.name]:
            raise ValueError("Changed endpoint control images")
        for route, images in torch.load(path, map_location="cpu", weights_only=True).items():
            ids = [i for i in range(10) if route == "clean" or r.ROUTES[1+i % 3] == route]
            checked += len(ids)
            for idx, img, pred in zip(ids, images, net(images).argmax(1).tolist(), strict=True):
                if pred != int(control["routes"][route]["pred"][idx]):
                    raise ValueError("CPU no-generator replay failed")
                rgb = Image.fromarray(img.permute(1, 2, 0).mul(255).round().byte().numpy())
                pixels[0, route, "direct", idx] = (rgb, pred)
    print("Replayed predictions on", checked, "floating-point examples,", len(pixels), "after merging anchors")
    return pixels


def grid(meta, pixels, title, note, columns, groups, *, reference=None):
    pitch, x0, h = 144, 283, 2055
    w = x0+pitch*len(columns)-25
    img, d = page(w, h, title, note)
    for left, right, head, color in groups:
        x = x0 + pitch*(left+right)/2
        label(d, x, 155, head, 22, color, "mm", True)
        d.line((x0+left*pitch-64, 179, x0+right*pitch+64, 179), color, width=3)
    for j, (_, _, text) in enumerate(columns):
        label(d, x0+j*pitch, 205, text, 20, INK, "mm", True)
    for i in range(10):
        y = 232+174*i
        d.rounded_rectangle((34, y, w-34, y+168), 10, fill="white", outline=RULE)
        label(d, 54, y+34, "真值   "+LABELS[i], 22, bold=True)
        label(d, 54, y+78, ATTACKS[i % 3], 20, MUTED)
        label(d, 54, y+115, Path(meta["test_ids"][i]).stem, 19, MUTED)
        if reference is not None:
            pred = int(reference[r.ROUTES[1+i % 3]]["pred"]["target"][i])
            label(d, 54, y+148, "参考   "+LABELS[pred], 19, GREEN if pred == i else RED)
        for j, (t, method, _) in enumerate(columns):
            route = "clean" if j == 0 else r.ROUTES[1+i % 3]
            rgb, pred = pixels[t, route, method, i]
            x = x0+j*pitch
            img.paste(rgb.resize((128, 128), Image.Resampling.NEAREST), (x-64, y+6))
            label(d, x, y+151, LABELS[pred], 19, GREEN if pred == i else RED, "mm", True)
    label(d, 46, h-41, "每类取预定的第一张图。按相同范围最近邻放大，绿色为判对，红色为误判。标注来自量化前的浮点图。", 21, MUTED)
    return img


def examples(meta, decisions):
    pixels = replay(meta, decisions)
    start = [(5, "raw", "干净图"), (5, "raw", "受扰图")]
    cols = (start + [(100, "first", "直接分类"), (100, "single_guided", "单场引导")]
            + [(t, "ref100", str(t)) for t in (20, 40, 100, 180)]
            + [(t, "sde", str(t)) for t in (60, 100, 180)])
    grid(meta, pixels, "CIFAR-10   |   降低生成起点后，哪些细节保留了下来？",
         "左侧参考为 100 档正负噪声的 MLP 预测特征直接分类。单场引导只用正噪声校正 100 档 DDIM 末图。数字为生成起点。",
         cols, [(0, 1, "输入", INK), (2, 3, "100 档单场", COLORS["first"]),
                (4, 7, "固定 100 档双场参考引导 DDIM", GREEN), (8, 10, "经典 DiffPure", COLORS["sde"])],
         reference=decisions[r.name("ddim", 100, "test")]["routes"]).save(DEST/"comparison.png", optimize=True)
    alternatives = [("first", "首步原图"), ("first_guided", "首步校正"), ("ref100", "末图校正"),
                    ("inside100", "轨迹内"), ("blur_guided", "模糊校正"), ("shuffled_guided", "打乱校正")]
    cols = start + [(t, k, text) for t in r.CONTROL_LEVELS for k, text in alternatives]
    grid(meta, pixels, "CIFAR-10   |   同一语义参考，分别校正什么图？",
         "参考固定在 100 档。模糊与打乱使用各自 DDIM 末图相对输入的改动幅度。每组第一列是未校正的首步图。",
         cols, [(0, 1, "输入", INK), (2, 7, "20 档", GREEN), (8, 13, "40 档", COLORS["first"])],
         reference=decisions[r.name("ddim", 100, "test")]["routes"]).save(DEST/"intervention.png", optimize=True)
    cols = start + [(t, method, f"参考 {t if method == 'guided' else 100}")
                    for t in (10, 20, 180) for method in ("guided", "ref100")]
    grid(meta, pixels, "CIFAR-10   |   参考档位与生成起点的交叉对照",
         "每组左右两图共用同一张浮点末图，分别用对应档位和 100 档的首步特征引导。", cols,
         [(0, 1, "输入", INK), (2, 3, "生成 10", GREEN), (4, 5, "生成 20", GREEN),
          (6, 7, "生成 180", COLORS["sde"])]).save(DEST/"cross.png", optimize=True)
    for k in ("first", "guided", "sde"):
        cols = start + [(t, k, str(t)) for t in r.LEVELS]
        image = grid(meta, pixels, "CIFAR-10   |   "+NAMES[k]+"在不同加噪档位下的图像",
                     "同一行来自同一张原图，使用同一组前向高斯噪声。上方数字为加噪档位。", cols,
                     [(0, 1, "输入", INK), (2, len(cols)-1, NAMES[k], COLORS[k])])
        image.save(DEST/(k+".png"), optimize=True)
    cols = start + [(0, "direct", "不生成")] + [(t, "ref100", str(t)) for t in r.LEVELS]
    grid(meta, pixels, "CIFAR-10   |   保持 100 档参考，只降低图像生成的起点",
         "各列使用同一份正负噪声平均的 MLP 预测特征和 10 次末图校正。不生成一列直接校正受扰输入。", cols,
         [(0, 1, "输入", INK), (2, 2, "对照", MUTED), (3, len(cols)-1, "DDIM 生成档位", COLORS["ref100"])]
         ).save(DEST/"ref100.png", optimize=True)
    stages = [("first", "首步图"), ("ddim", "DDIM"), ("guided", "末图引导"),
              ("inside", "轨迹内引导"), ("sde", "DiffPure"), ("sde_guided", "SDE 引导")]
    cols = start + [(t, k, text) for t in (50, 180) for k, text in stages]
    grid(meta, pixels, "CIFAR-10   |   同一张受扰图的六种输出",
         "比较较低的 50 档与原生成起点 180 档。两组都使用各自档位的匹配参考，MLP 均用 5 万张干净图训练。", cols,
         [(0, 1, "输入", INK), (2, 7, "50 档", GREEN), (8, 13, "180 档", COLORS["sde"])]
         ).save(DEST/"stages.png", optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    tables = r.verify()
    DEST.mkdir(parents=True, exist_ok=True)
    curves(tables).save(DEST/"curves.png", optimize=True)
    ablations(tables).save(DEST/"controls.png", optimize=True)
    fixed_reference(tables).save(DEST/"fixed_reference.png", optimize=True)
    if args.examples:
        examples(*r.load()[:2])
