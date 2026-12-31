"""Plot same-prior MSTAR trade-offs from the small, committed CSV tables."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[3]/"docs/research/divide_conquer"
DATA = ROOT/"results/mstar_test"
DARK, GRAY = "#152941", "#51637B"
BLUE, GREEN, ORANGE = "#185695", "#007866", "#BC440A"


def rows(name):
    with (DATA/(name+".csv")).open(encoding="utf-8", newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["group"]=="attack_mean"]


def main():
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DengXian"):
        if family in {f.name for f in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = [family,"DejaVu Sans"]
            break
    plt.rcParams.update({"axes.unicode_minus":False, "axes.labelcolor":DARK,
                         "xtick.color":GRAY,"ytick.color":GRAY,"font.size":10})
    scores = {r["variant"]: r for r in rows("summary")}
    pairs = {(r["left"],r["right"]):r for r in rows("paired")}
    fig, (ax,bx) = plt.subplots(1,2,figsize=(12.2,5.5),gridspec_kw={"width_ratios":[1.11,1]})
    fig.subplots_adjust(left=.069, right=.974, top=.755, bottom=.20, wspace=.40)
    fig.text(.028,.915,"MSTAR   |   区域选择、分类恢复和图像保真",fontsize=17,weight="bold",color=DARK)
    fig.text(.028,.849,"线性幅度图  ·  ResNet-18 固定攻击  ·  200 张共享原图  ·  三种攻击等权  ·  单次净化",
             color=GRAY,fontsize=10.5)
    for axis in [ax,bx]:
        axis.spines[["top","left","right"]].set_visible(False)
        axis.spines["bottom"].set_color("#C5D2DA")
        axis.set_axisbelow(True)
        axis.grid(color="#E1E7EC",lw=.7)
        axis.tick_params(length=0,pad=5)
    uniform = ["u200","u120","u108","u100"]
    xx = [float(scores[k]["ssim"]) for k in uniform]
    yy = [float(scores[k]["accuracy"])*100 for k in uniform]
    ax.plot(xx, yy, color=BLUE, lw=1.5, linestyle="--", alpha=.65)
    offsets = {"u200":(7,1),"u120":(-10,-5),"u108":(-6,-15),"u100":(-1,-16),
               "dc200":(0,14),"top15":(6,7)}
    for k in [*uniform, "dc200","top15"]:
        x, y = float(scores[k]["ssim"]),float(scores[k]["accuracy"])*100
        c,marker,label = ((BLUE,"o","统一 "+k[1:]) if k.startswith("u") else
                          ((ORANGE,"D","异质 200/100") if k=="dc200" else (GREEN,"s","强噪 15%")))
        ax.scatter(x,y,s=65,marker=marker,zorder=4,ec="white",lw=.6,color=c)
        a,b = offsets[k]
        ax.annotate(label,(x,y),xytext=(a,b),textcoords="offset points",color=c,
                    ha="right" if a<0 else ("center" if a==0 else "left"),va="center",fontsize=9.8)
    ax.margins(x=.12,y=.2)
    ax.set_ylabel("攻击图净化后准确率")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    ax.set_xlabel("净化图与干净图的 SSIM",labelpad=10)
    settings = [("dc200","u100","统一 100"),("dc200","u108","统一 108"),
                ("dc200","shift200","平移掩码"),("dc200","empty200","空掩码"),
                ("dc200","nojumps200","关闭前跳"),
                ("top15","shift15","平移 15%"),("top15","u120","统一 120")]
    labels, coords = [], []
    for i,(k,base,label) in enumerate(settings):
        row = pairs[k,base]
        c = ORANGE if k=="dc200" else GREEN
        y = len(settings)-i-1
        low, mid, high = [100*float(row[f]) for f in ("accuracy_lo","accuracy","accuracy_hi")]
        bx.plot([low,high],[y,y],lw=2,color=c)
        bx.scatter(mid,y,s=38,color=c,zorder=4,ec="white",lw=.7)
        bx.text(high+.4,y,f"{mid:+.1f}",color=c,va="center",fontsize=9)
        coords.extend([low,high])
        labels.append(label)
    bx.set_yticks(range(len(labels)),labels[::-1])
    bx.set_ylim(-.5,len(settings)-.5)
    span = max(coords)-min(coords)
    bx.set_xlim(min(min(coords),0)-.08*span,max(max(coords),0)+.24*span)
    bx.axvline(0,color=GRAY,ls="--",lw=1)
    bx.axhline(1.5,color="#C5D2DA",lw=.9)
    bx.set_xlabel("相对各行对照的准确率变化（百分点）",labelpad=10)
    fig.text(.028,.052,"左图越靠右上越好。右图为同原片配对差及 95% 重采样区间。橙色代表原档，绿色代表强噪 15% 版本。",
             color=GRAY,fontsize=9.8)
    (ROOT/"figures").mkdir(parents=True,exist_ok=True)
    fig.savefig(ROOT/"figures/mstar_tradeoff.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
