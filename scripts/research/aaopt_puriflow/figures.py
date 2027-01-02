"""Chinese paired result figures; archived summaries are sufficient except for example strips."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / "docs/research/aaopt_puriflow"
OUT = DOC / "figures"
DATASETS = {"cifar10": "CIFAR-10", "mstar": "MSTAR Linear"}
INK, TEXT, AQUA, RED, BLUE, GREY = "#132D43", "#445D70", "#007669", "#B4452D", "#345BB6", "#8497A8"
LINES = "#D9E3EA"
METHODS = [
    ("input", "输入"), ("diffpure", "DiffPure"), ("mdsr", "仅 MDSR"),
    ("puriflow", "PuriFlow · SDE"), ("iosd", "ScoreOpt-O"), ("puriflow_iosd", "PuriFlow · iOSD"),
    ("iosd_fixed", "ScoreOpt-O · 20 步"), ("puriflow_iosd_fixed", "超分 + iOSD · 20 步"),
    ("aaopt_prior_fixed", "仅图像先验"), ("aaopt_fixed", "AAOpt · 公开方向"), ("aaopt_paper_fixed", "AAOpt · 正文方向"),
]


def style():
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        mpl.rcParams.update({"font.family": name, "font.size": 10, "text.color": INK,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "axes.spines.left": False, "axes.spines.bottom": False,
                             "axes.unicode_minus": False, "axes.labelcolor": TEXT,
                             "axes.titlecolor": INK, "axes.grid": False,
                             "xtick.color": TEXT, "ytick.color": TEXT,
                             "xtick.major.size": 0, "ytick.major.size": 0})
        return
    raise RuntimeError("Need a CJK font")


def records(dataset, table):
    with (DOC/dataset/(table+".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def header(fig, title, sub, note):
    fig.text(.035, .953, title, fontsize=18, weight="bold", va="top")
    fig.text(.035, .887, sub, fontsize=11, color=TEXT, va="top")
    fig.text(.035, .034, note, fontsize=9.5, color=TEXT, va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT/(name+".png"), dpi=160, facecolor="white", metadata={"Software":"advpur"})
    plt.close(fig)


def performance():
    fig, axes = plt.subplots(1, 2, figsize=(13.3, 7.2))
    fig.subplots_adjust(left=.165, right=.962, top=.758, bottom=.14, wspace=.16)
    header(fig, "同一分类器读取净化图的准确率", "每个数据集固定 200 张原图，每类 20 张。每行使用相同的 ResNet-18 权重。",
           "攻击均值取 PGD-20、FGSM、AutoAttack 的等权平均。攻击作用于原分类器，图中结果不代表对完整防御链的白盒鲁棒性。")
    for j, (dataset, title) in enumerate(DATASETS.items()):
        ax = axes[j]
        rows = {(r["method"], r["route"]):float(r["accuracy"]) for r in records(dataset,"summary")}
        ax.set_title(title, fontsize=14, weight="bold", loc="left", pad=12)
        y = np.arange(len(METHODS))
        for i, (method, label) in enumerate(METHODS):
            color = RED if method.startswith("aaopt") else AQUA
            if method in ("input", "diffpure", "iosd", "aaopt_prior_fixed", "iosd_fixed"):
                color = TEXT
            clean, attack = rows[method,"clean"], rows[method,"attacks"]
            ax.barh(i, attack, height=.42, color=color, alpha=.92)
            ax.scatter(clean, i, facecolors="white", edgecolors=BLUE, linewidth=1.6, zorder=3, s=48)
            ax.text(106, i, f"{attack:.1f}", va="center", color=color, ha="right", fontsize=10, weight="bold")
            ax.text(119, i, f"{clean:.1f}", va="center", color=BLUE, ha="right", fontsize=10)
        ax.text(106, -1.02, "攻击", color=TEXT, ha="right", va="center", fontsize=9)
        ax.text(119, -1.02, "干净", color=BLUE, ha="right", va="center", fontsize=9)
        for pos in [1.5, 3.5, 5.5, 7.5]:
            ax.axhline(pos, color=LINES, lw=.9, zorder=0)
        ax.set_xlim(0, 121)
        ax.set_ylim(len(y)-.45, -.56)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_yticks(y, [v for k, v in METHODS] if not j else [])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINES, lw=.6)
    save(fig, "performance")


def intervals():
    options = [
        ("puriflow", "diffpure", "MDSR + SDE   对   SDE"),
        ("puriflow", "cubic_sde", "MDSR + SDE   对   插值 + SDE"),
        ("puriflow_iosd", "iosd", "MDSR + iOSD   对   iOSD"),
        ("puriflow10", "diffpure10", "MDSR + 10 档   对   10 档"),
        ("aaopt_fixed", "aaopt_prior_fixed", "AAOpt 公开方向   对   仅图像先验"),
        ("aaopt_paper_fixed", "aaopt_prior_fixed", "AAOpt 正文方向   对   仅图像先验"),
        ("aaopt_fixed", "aaopt_zero_fixed", "公开方向   对   同方向零残差"),
        ("aaopt_paper_fixed", "aaopt_zero_paper_fixed", "正文方向   对   同方向零残差"),
    ]
    fig, axes = plt.subplots(1,2,figsize=(13.8, 7.1))
    fig.subplots_adjust(left=.245, right=.975, top=.75, bottom=.17, wspace=.23)
    header(fig, "增加一个模块，原分类器能多认对多少", "三种固定攻击的平均准确率之差，单位为百分点。圆点是配对差值，线段是 95% 区间。",
           "按类别在 200 个原图 ID 内重抽 10,000 次，每次保留同一张图的全部攻击视图。区间未校正多重比较，不涵盖跨随机种子的变化。")
    for j,(ds,label) in enumerate(DATASETS.items()):
        ax = axes[j]
        rows = {(r["method"],r["reference"]):r for r in records(ds,"paired") if r["route"]=="attacks"}
        ax.set_title(label, fontsize=14, weight="bold", pad=12, loc="left")
        ax.axvline(0,color=TEXT,lw=1)
        y = np.arange(len(options))
        extremes = [0]
        for i,(m,ref,_) in enumerate(options):
            a = rows[m,ref]
            v,lo,hi = [float(a[k]) for k in ("delta_pp","low","high")]
            extremes.extend((lo,hi))
            c = RED if hi < 0 else AQUA if lo > 0 else GREY
            ax.plot([lo,hi],[i,i],color=c,lw=2.6,solid_capstyle="round")
            ax.scatter(v,i,s=52,c=c,edgecolor="white",lw=.8,zorder=3)
            ax.text(.99,i,f"{v:+.2f}",ha="right",va="center",color=c,weight="bold",transform=ax.get_yaxis_transform())
        lo,hi = min(extremes),max(extremes)
        span = max(1,hi-lo)
        ax.set_xlim(lo-.08*span,hi+.27*span)
        ax.set_ylim(len(y)-.4,-.6)
        ax.axhline(3.5,color=LINES)
        ax.set_yticks(y,[v for m,ref,v in options] if j==0 else [])
        ax.set_xlabel("左侧方法的增益（百分点）")
        ax.set_axisbelow(True)
        ax.grid(axis="x",ls=":",color=LINES)
    save(fig,"paired")


def training():
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.3))
    fig.subplots_adjust(left=.09,right=.965,top=.773,bottom=.15,hspace=.38,wspace=.22)
    header(fig, "AAOpt 扰动模型在哪些噪声档有效", "纵轴为噪声预测均方误差与零残差解析基线之比，低于 1 表示误差更小。",
           "上排用固定验证子集，竖线标出按全时间误差选中的训练步。下排在独立抽取的验证样本上使用相同噪声，阴影为递减（绿）和均匀（红）调度的档位。")
    for j,(ds,label) in enumerate(DATASETS.items()):
        obj = json.loads((DOC/ds/"training.json").read_text(encoding="utf-8"))
        ax = axes[0,j]
        ax.set_title(label, fontsize=13,weight="bold",loc="left",pad=10)
        for key,name,c in (("uniform","全时间",BLUE),("window","均匀调度区间",RED)):
            series = [r["val"][key] for r in obj["history"]]
            y = [s["eps_mse"]/s["zero_eps_mse"] for s in series]
            x = [r["step"]/1000 for r in obj["history"]]
            ax.plot(x,y,label=name,lw=2,color=c)
        ax.axvline(obj["selected"]/1000,color=GREY,ls="--",lw=1)
        ax.set_xlabel("训练步数（千步）")
        ax.legend(loc="best", frameon=False, ncol=2, fontsize=9)
        ax = axes[1,j]
        ax.axvspan(10,200,alpha=.09,color=AQUA)
        ax.axvspan(150,350,alpha=.09,color=RED)
        rows = records(ds,"validation_by_time")
        for cond,name,c in (("linf8","8/255",AQUA),("linf4","4/255",BLUE),("l2_10","L2 = 1",RED)):
            use = [r for r in rows if r["condition"] == cond]
            ax.plot([int(r["t"]) for r in use], [float(r["relative_mse"]) for r in use],
                    marker="o",ms=3.5,color=c,label=name,lw=1.6)
        ax.legend(loc="best", frameon=False,ncol=3,fontsize=9)
        ax.set_xlabel("DDPM 噪声档")
        for a in axes[:,j]:
            a.axhline(1,color=INK,lw=.8,ls=":")
            a.grid(axis="y",color=LINES,alpha=.6,lw=.7)
            a.set_yscale("log")
            if j == 0:
                a.set_ylabel("相对误差（对数坐标）")
    save(fig,"training")


def examples(ds):
    import torch
    from advpur.research.aaopt_puriflow import protocol as p
    from advpur.research.aaopt_puriflow.report import payload
    cohort = json.loads((DOC/ds/"cohort.json").read_text(encoding="utf-8"))
    labels = torch.tensor(cohort["labels"])
    # Set in advance: first 6 classes, first ID per class, regardless of prediction or quality.
    indices = list(range(6))
    names = [("input","干净原图"),("input","PGD-20"),("diffpure","DiffPure"),("mdsr","仅超分"),
             ("puriflow","超分 + SDE"),("puriflow_iosd","超分 + iOSD"),("aaopt_fixed","AAOpt 公开"),("aaopt_paper_fixed","正文方向")]
    fig, ax = plt.subplots(len(indices),len(names),figsize=(13.5,12.1))
    fig.subplots_adjust(left=.05,right=.97,top=.855,bottom=.07,wspace=.07,hspace=.31)
    fig.text(.045,.956,DATASETS[ds]+"   同一原图的净化结果",fontsize=18,weight="bold")
    fig.text(.045,.916,"按预先固定的测试顺序取前 6 个原图，图下为 ResNet-18 的预测。绿色为判对，红色为判错。",fontsize=11,color=TEXT)
    fig.text(.045,.023,"所有图使用相同的 [0,1] 显示范围。首列下方给出真实类别与原图预测，其余列输入均来自同一张 PGD-20 图。",fontsize=9.5,color=TEXT)
    ids = []
    for col,(method,title) in enumerate(names):
        route = p.ROUTES[0 if col==0 else 1]
        data,_ = payload(ds,cohort,method,route)
        ax[0,col].set_title(title,fontsize=11,weight="bold",pad=8)
        for row,i in enumerate(indices):
            a = ax[row,col]
            a.set_xticks([])
            a.set_yticks([])
            im = data["image"][i]
            if im.size(0) == 1:
                a.imshow(im[0].numpy(),cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            else:
                a.imshow(im.permute(1,2,0).numpy(),interpolation="nearest")
            pred = data["pred"][i].item()
            txt = cohort["classes"][pred]
            if col == 0:
                ids.append(cohort["ids"][i])
                txt = cohort["classes"][labels[i]]+" / "+txt
            a.set_xlabel(txt,fontsize=8.6,color=AQUA if labels[i]==pred else RED,labelpad=2)
    save(fig,ds+"_examples")
    (OUT/(ds+"_ids.json")).write_text(json.dumps(ids,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    style()
    performance()
    intervals()
    training()
    if args.examples:
        for ds in DATASETS:
            examples(ds)
