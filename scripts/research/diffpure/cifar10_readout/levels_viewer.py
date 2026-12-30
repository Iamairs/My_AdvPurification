"""Build one offline comparison page from the CPU-verified 32x32 samples and archived tables."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from levels_figures import LABELS, ATTACKS, r, replay

DESCRIPTIONS = {
    "ref100": ("固定 100 档参考", "生成起点", "100 档双场 MLP 参考，校正所选起点的 DDIM 末图。"),
    "guided": ("同档 MLP 末图引导", "共同档位", "参考与生成采用相同的档位，在 DDIM 末图上校正 10 次。"),
    "single_guided": ("单场 MLP 末图引导", "共同档位", "只对一张首步图做特征回归，用预测特征校正同档 DDIM 末图。"),
    "pair_guided": ("原特征末图引导", "共同档位", "直接平均正负噪声下的首步图深层特征，省去 MLP，校正同档 DDIM 末图。"),
    "first": ("首步图直接分类", "加噪档位", "只取第一张干净估计图，直接送入原分类器。"),
    "ddim": ("完整 DDIM", "生成起点", "无引导。20 次反向更新，起点低于 20 时逐档更新。"),
    "inside": ("轨迹内引导", "共同档位", "同档双场 MLP 参考，在最后至多 10 次 DDIM 更新内引导。"),
    "sde": ("经典 DiffPure", "加噪档位", "反向 VP-SDE 逐档积分，100 为项目默认档。"),
    "sde_guided": ("DiffPure 末图引导", "共同档位", "用同档双场 MLP 参考校正随机 VP-SDE 末图。"),
    "gen180": ("固定 180 档生成", "参考档位", "改变匹配参考的档位，校正同一张 180 档 DDIM 末图。"),
    "short": ("DDIM 反向 5 次", "生成起点", "保留加噪档位和首步，只改变反向求解的次数。"),
    "full": ("DDIM 逐档反向", "生成起点", "反向次数等于所选档位，与随机 VP-SDE 分开比较。"),
    "short_guided": ("反向 5 次后引导", "共同档位", "只做 5 次 DDIM 反向更新，再用同档双场 MLP 参考校正末图。"),
    "full_guided": ("逐档反向后引导", "共同档位", "在每个档位都做 DDIM 反向更新，再用同档双场 MLP 参考校正末图。"),
    "direct": ("直接校正输入", "不生成", "仅用 100 档双场 MLP 参考做 10 次图像校正，省去反向生成。"),
    "first_guided": ("低档首步图校正", "首步档位", "用 100 档双场 MLP 参考校正低档首步图。没有后续 DDIM 更新。"),
    "inside100": ("低档轨迹内引导", "生成起点", "用 100 档双场 MLP 参考在低档 DDIM 的最后 10 个反向步内引导。"),
    "single100": ("单场参考校正末图", "生成起点", "用 100 档单场 MLP 参考校正低档 DDIM 末图。"),
    "first_single100": ("单场参考校正首步", "首步档位", "用 100 档单场 MLP 参考校正低档首步图。"),
    "inside_single100": ("单场参考轨迹内引导", "生成起点", "用 100 档单场 MLP 参考在低档 DDIM 的最后 10 个反向步内引导。"),
    "pair100": ("原特征校正低档末图", "生成起点", "用 100 档正负场的原特征平均值校正低档 DDIM 末图。"),
    "blur_guided": ("等幅模糊再校正", "幅度来自", "对照组。先模糊再匹配 DDIM 的逐图改动量，用 100 档双场 MLP 参考校正。"),
    "noise_guided": ("等幅加噪再校正", "幅度来自", "对照组。用高斯噪声匹配 DDIM 的逐图改动量，用 100 档双场 MLP 参考校正。"),
    "shuffled_guided": ("打乱残差再校正", "幅度来自", "对照组。打乱 DDIM 的残差位置并匹配幅度，用 100 档双场 MLP 参考校正。"),
    "scaled_first_guided": ("等幅首步再校正", "首步档位", "对照组。缩放首步改动量匹配 DDIM，再用 100 档双场 MLP 参考校正。"),
    "raw": ("未处理输入", "不加噪", "输入直接送入冻结 ResNet-18。"),
}


def atlas(items):
    image = Image.new("RGB", (320, 64))
    for j, (rgb, *_) in enumerate(items):
        image.paste(rgb, ((j % 10)*32, (j//10)*32))
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def export(tables, meta, decisions, measures, images):
    acc, quality = [{(row["level"], row["method"]): row for row in tables[k]}
                    for k in ("accuracy", "quality")]
    controls = {(row["level"], row["method"]): row for row in tables["intervention"]
                if row["method"] not in ("first", "ddim", "ddim_guided")}
    acc.update(controls)
    quality.update(controls)
    payload = dict(labels=LABELS, attacks=ATTACKS, ids=[Path(i).stem for i in meta["test_ids"][:10]],
                   names=DESCRIPTIONS, methods={})
    for method in DESCRIPTIONS:
        group = payload["methods"][method] = {}
        for t in (0, *r.LEVELS):
            if (t, method) not in acc:
                continue
            level = 5 if method == "raw" else t
            phase = ("direction" if (t, method) in controls else
                     "sde" if method.startswith("sde") else "steps" if method in r.STEP_METHODS
                     else "ddim")
            key = "endpoint_test" if method == "direct" else r.name(phase, level, "test")
            items = []
            for j in range(20):
                i = j % 10
                route = "clean" if j < 10 else r.ROUTES[1+i % 3]
                rgb, pred = images[level, route, method, i]
                q = measures[key][route] if method == "direct" else measures[key][route][method]
                items.append((rgb, pred, q["ssim"][i], q["rmse"][i]))
            row, stats = acc[t, method], quality[t, method]
            group[t] = dict(png=atlas(items), cases=[v[1:] for v in items],
                            scores=[row[k] for k in ("clean", "pgd", "fgsm", "aa", "mean")],
                            ssim=stats["ssim"], rmse=stats["rmse"])
    payload["reference"] = {k: {} for k in ("target", "single", "pair")}
    for t in r.LEVELS:
        cases = decisions[r.name("ddim", t, "test")]["routes"]
        for k, levels in payload["reference"].items():
            preds = [int(cases["clean" if j < 10 else r.ROUTES[1+(j % 10) % 3]]["pred"][k][j % 10])
                     for j in range(20)]
            levels[t] = dict(cases=preds, mean=acc[t, k]["mean"])
    template = Path(__file__).with_name("levels_viewer.html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    if template.count("__ARCHIVE__") != 1:
        raise ValueError("Wrong viewer template")
    (r.DOC/"compare.html").write_text(template.replace("__ARCHIVE__", data), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    summary = r.verify()
    meta, decisions, metrics = r.load()
    export(summary, meta, decisions, metrics, replay(meta, decisions))
