"""用留出标量表画配对结果。--examples 另需留存的三组浮点图。"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json
from scripts.research.local_reliability import figures as fig
from scripts.research.local_reliability.adaptive import analyze as a, holdout as h

fig.FOLDER = a.BASE.parent/"figures"
PURPLE = "#765096"
ROWS = {
    a.PRIMARY: "ResNet-18 三攻击",
    "resnet18/pgd_8_255": "ResNet-18   PGD 8",
    "resnet18/fgsm_8_255": "ResNet-18   FGSM 8",
    "resnet18/autoattack_8_255": "ResNet-18   AA 8",
    "vit_tiny_patch16/pgd_8_255": "ViT   PGD 8",
    "vgg19/pgd_8_255": "VGG19   PGD 8",
    "resnet18/pgd_4_255": "ResNet-18   PGD 4",
    "vit_tiny_patch16/pgd_4_255": "ViT   PGD 4",
    "clean": "干净图   ResNet-18",
}


def data(name):
    with (a.BASE/(name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def row_style(ax, *, labels):
    n = len(ROWS)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE9F0", lw=.75)
    ax.set_ylim(n-.5, -.5)
    ax.set_yticks(range(n), list(ROWS.values()) if labels else [])
    ax.tick_params(axis="both", length=0, pad=7)
    ax.axhspan(-.5, .5, color="#EAF3F9", zorder=-3)
    for idx in (3.5, 5.5, 7.5):
        ax.axhline(idx, color="#DAE4EB", lw=.85)


def save(figure, name):
    figure.savefig(fig.FOLDER/(name+".png"), dpi=155, facecolor="white")
    fig.plt.close(figure)


def effects():
    data_map = {(row["group"], row["left"]):row for row in data("paired") if row["right"] == "positive120"}
    f, axes = fig.plt.subplots(1, 3, figsize=(12.5, 6.7), gridspec_kw={"width_ratios":[1.3, 1., 1.]})
    f.subplots_adjust(left=.16, right=.97, top=.765, bottom=.138, wspace=.16)
    f.text(.025,.94,"相同原片、相同噪声下，融合两路净化图改变了什么？", size=16, weight="bold")
    f.text(.025,.882,"每项显示相对正向 120 档的配对变化。横线为 200 个原片按类别重采样的 95% 区间。", color=fig.GRAY)
    for j,(metric, title, factor) in enumerate([("accuracy","来源准确率变化  /  百分点",100),
                                              ("ssim","SSIM 增量",1), ("rmse","RMSE 降低量  /  灰度级",-1)]):
        ax = axes[j]
        row_style(ax, labels=j==0)
        ax.set_title(title, pad=10, size=11.5, weight="bold")
        ax.axvline(0, color="#648096", lw=1.3)
        if j == 0:
            ax.axvline(-3, color=fig.RED, ls=":", lw=1.25)
        for name, off, color, label, shape in [("local120",-.14,fig.TEAL,"固定 120 档局部融合","o"),
                                               ("adaptive",.14,fig.AMBER,"60 / 120 档自适应融合","D")]:
            for i,group in enumerate(ROWS):
                row = data_map[group,name]
                center, l, r = (factor*float(row[metric+s]) for s in ("","_lo","_hi"))
                ax.plot([l,r], [i+off]*2, color=color, lw=1.65, solid_capstyle="round")
                ax.plot(center, i+off, shape, color=color, ms=6, mec="white", mew=.7, label=label if not i else None)
        ax.margins(x=.08)
    f.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right",
             bbox_to_anchor=(.98,.982), ncol=1, handletextpad=.2, fontsize=10)
    f.text(.025,.027,"向右表示改善。红虚线为预设的 −3 个百分点界限。8、4 表示扰动上限为 8/255、4/255。AA 为固定 AutoAttack。", color=fig.GRAY, size=9.5)
    save(f, "effects")


def allocation():
    stats = {r["group"]:r for r in data("selection") if r["method"] == "adaptive"}
    f, (ax,bx,cx) = fig.plt.subplots(1, 3, figsize=(12.5,6.3), gridspec_kw={"width_ratios":[1,1.5,.97]})
    f.subplots_adjust(left=.159, right=.972, top=.756, bottom=.144, wspace=.22)
    f.text(.025,.925,"自适应选档能否挑出受益的图？", weight="bold", size=16)
    f.text(.025,.863,"同组内保持 120 档的使用比例，计算随机挑选原片的期望。两种分配共用相同的 60 和 120 档候选图。",color=fig.GRAY)
    for axis, title in zip([ax,bx,cx], ["选用 120 档的比例", "比随机选档多判对  /  百分点", "命中受益  |  命中受损"]):
        axis.set_title(title, pad=11, size=11.5, weight="bold")
        row_style(axis, labels=axis==ax)
    ax.set_xlim(0,1.23)
    ax.set_xticks([0,.5,1], ["0","50%","100%"])
    bx.axvline(0, lw=1.3, color="#648096")
    cx.set_xticks([])
    cx.set_xlim(0,1)
    for i,g in enumerate(ROWS):
        r = stats[g]
        ratio = int(r["strong"])/(int(r["n_ids"])*int(r["draws"]))
        ax.barh(i,ratio,height=.43,color=fig.BLUE)
        ax.text(ratio+.025, i, f"{ratio:.1%}", ha="left", va="center", size=9.2)
        val, lo, hi = (float(r[k])*100 for k in ("accuracy","gain_lo","gain_hi"))
        bx.plot([lo,hi],[i,i],lw=2.2,color=PURPLE,solid_capstyle="round")
        bx.plot(val,i,"o",color=PURPLE,ms=7,mec="white",mew=.7)
        for x, num, den, color in [(.25,"captured","beneficial",fig.TEAL),(.75,"paid","harmful",fig.RED)]:
            val = r[num]+" / "+r[den] if int(r[den]) else "—"
            cx.text(x,i,val,va="center",ha="center",color=color,weight="bold")
    f.text(.025,.028,"受益指换至 120 档后由错变对，受损指由对变错。横线为重新估计各组分配比例的 95% 配对区间，横线过零时方向未确定。",size=9.4,color=fig.GRAY)
    save(f,"selection")


def examples(key, title, stem):
    spec = json.loads((a.BASE/"protocol.json").read_text(encoding="utf8"))["identity"]
    meta, opts = spec["cohort"], spec["opts"]
    names = [chip.split("/")[1] for chip in meta["ids"][:10]]
    source = key.split("/")[0] if key != "clean" else "resnet18"
    batch = opts["batch"]
    folder = root/opts["output"]
    outputs = [h.load(folder, spec, key, i) for i in range(a.N//batch)]
    clean = [h.load(folder, spec, "clean", i) for i in range(a.N//batch)]
    labels = fig.torch.tensor(meta["labels"])
    methods = opts["previews"]
    good = {k: fig.torch.cat([rec["scores"][k][source] for rec in outputs]) == labels for k in methods}
    eligible = fig.torch.ones_like(labels, dtype=fig.torch.bool)
    if key != "clean":
        eligible &= fig.torch.cat([rec["scores"]["raw"]["rmse"] for rec in outputs]) > 0.
    chosen, counts = fig.choose(good["local120"], good["positive120"], eligible)
    rows = []
    for idx in chosen:
        i, j = divmod(idx, batch)
        rec = outputs[i]
        row = [(fig.rgb(clean[i]["images"]["raw"][j]), f"{names[int(labels[idx])]}  ·  #{idx}", None)]
        for k in methods:
            if key == "clean" and k == "raw":
                continue
            prediction = names[int(rec["scores"][k][source][j])]
            rmse = float(rec["scores"][k]["rmse"][j])
            row.append((fig.rgb(rec["images"][k][j]), f"{prediction}   {rmse:.1f}", bool(good[k][idx])))
        rows.append(row)
    headers = ["原片"]+([] if key=="clean" else ["受扰输入"])+[
        "无引导 120", "正向 120", "两路平均", "平均补方差", "局部融合 120", "自适应"]
    fig.grid(title, "按局部融合 120 与正向 120 的对错组合各取首例。下方为预测与相对原片的 RMSE。绿色判对，红色判错。", headers, rows, stem)
    atomic_json(fig.FOLDER/(stem+".json"), dict(group=key, reader=source, order=["local120","positive120"],
                rule="first index per non-empty stratum, all clean or nonzero perturbation", counts=counts,
                methods=methods, index=chosen, ids=[meta["ids"][i] for i in chosen],
                adaptive_level=[int(60+60*outputs[i//batch]["signal"]["high"][i%batch]) for i in chosen]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    fig.setup()
    a.read()
    effects()
    allocation()
    if args.examples:
        examples("vit_tiny_patch16/pgd_8_255", "ViT 自身 PGD-20   |   图像质量和判读结果会一起改善吗？","vit")
        examples("resnet18/pgd_8_255", "ResNet-18 自身 PGD-20   |   反向扩散与局部对比度","pgd")
        examples("clean", "干净图输入   |   ResNet-18 如何读取净化后的原片？","clean")
    print(fig.FOLDER)
