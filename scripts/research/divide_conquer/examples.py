"""Matched inputs and first stochastic outputs, with deterministic case selection."""
import argparse
from pathlib import Path
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.artifacts import atomic_json
from advpur.common.config import resolve_path
from advpur.research.divide_conquer import protocol as p
from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as base
from mstar_report import load_record

FOLDER = p.DOC/"figures"
FOLDER.mkdir(parents=True, exist_ok=True)
font = next((f for f in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","DengXian"]
             if f in {n.name for n in font_manager.fontManager.ttflist}), None)
if font:
    plt.rcParams["font.family"] = [font, "DejaVu Sans"]


def rgb(x):
    return x.detach().cpu().expand(3,-1,-1).permute(1,2,0).numpy()


def overlay(x, mask):
    return np.where(mask.permute(1,2,0).numpy().astype(bool),
                    .35*rgb(x)+.65*np.array([1.,.28,.05]), rgb(x))


def grid(title, subtitle, headers, rows, path):
    h = len(rows)
    width = len(headers)
    fig = plt.figure(figsize=(width*1.64, h*1.95+1.1), facecolor="white")
    fig.text(.024, .976, title, va="top", fontsize=15, weight="bold", color="#0F243B")
    fig.text(.024, .976-.405/fig.get_figheight(), subtitle, va="top", fontsize=9, color="#405061")
    axes = fig.subplots(h, width, squeeze=False)
    fig.subplots_adjust(left=.024, right=.98, bottom=.052, top=1.-1.28/fig.get_figheight(), wspace=.07, hspace=.28)
    for i, row in enumerate(rows):
        for j, (image, text, good) in enumerate(row):
            ax = axes[i,j]
            if image.ndim == 1:
                ax.set_facecolor("#F5F8FB")
                extent = image.sum()
                palette = ["#9BB0C8"]*10
                palette[int(image.argmax())] = "#19527E"
                ax.bar(np.arange(10), image, color=palette, width=.78)
                ax.set_xlim(-.65,9.65)
                ax.set_ylim(-.16*extent,1.06*extent)
                for n in range(10):
                    ax.text(n,-.085*extent,str(n),ha="center",va="center",fontsize=7.5,color="#456078")
                ax.axhline(0,color="#526C8F",lw=.8)
                ax.set_box_aspect(1)
            else:
                ax.imshow(image, interpolation="nearest")
            if i == 0:
                ax.set_title(headers[j], fontsize=10, pad=8, color="#0f243b")
            ax.set_axis_off()
            color = "#36465A" if good is None else ("#00755B" if good else "#AE3229")
            ax.text(.5,-.055,text,transform=ax.transAxes,va="top",ha="center",color=color,fontsize=9)
    fig.savefig(path, dpi=155, bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def choose(a, b):
    """First sample within each of four outcome strata, in the published order."""
    result = []
    for good, other in [(True,False),(False,True),(True,True),(False,False)]:
        ids = torch.where((a==good)&(b==other))[0]
        if len(ids):
            result.append(int(ids[0]))
    return result


def mstar():
    opts = p.settings("mstar_linear")
    out = resolve_path(opts["output"])/"test"
    meta = base.read_json(out/"protocol.json")
    seed = opts["test_seeds"][0]
    names = base.read_json(p.ROOT/"docs/research/diffpure/mstar_linear/cross_attack/results/protocol.json")["classes"]
    group = "resnet18/pgd_8_255"
    inputs = load_record(out, meta, opts, "raw", seed, "clean")["output"]
    values = {k: load_record(out, meta, opts, k, seed, group)
              for k in ["raw","dc200","shift200","u100","u200"]}
    y = torch.tensor(meta["labels"])
    correct = {k: z["scores"]["resnet18"]==y for k,z in values.items()}
    ids = choose(correct["dc200"], correct["u100"])
    rows = []
    for j in ids:
        def view(k):
            pred = int(values[k]["scores"]["resnet18"][j])
            return rgb(values[k]["output"][j]), names[pred], bool(correct[k][j])
        mask = values["dc200"]["mask"][j]
        rows.append([(rgb(inputs[j]), names[int(y[j])], None), view("raw"),
                     (overlay(values["raw"]["output"][j], mask), f"{float(mask.mean()):.1%}", None),
                     view("dc200"), view("shift200"),view("u100"),view("u200")])
    grid("MSTAR   |   相同 PGD-20 输入，不同加噪策略",
         "橙色为强噪声区。首列为真值，图下为 ResNet-18 预测。按异质与统一 100 档的对错组合各取首例。",
         ["干净图","对抗图","区域及占比","异质 200/100","等面积错位","统一 100","统一 200"], rows, FOLDER/"mstar.png")
    atomic_json(FOLDER/"mstar.json",dict(seed=seed, group=group, sample_ids=[meta["ids"][i] for i in ids]))


def cifar(seed, eager):
    from cifar_report import read
    meta, x, y, indices, values = read("dc200",seed,eager)
    names = ["飞机","汽车","鸟","猫","鹿","狗","蛙","马","船","卡车"]
    rows = []
    ids = choose(values["adv_voted"]==y, values["adv_predictions"][:,0]==y)
    count = values["adv_predictions"].shape[1]
    for j in ids:
        mask = values["adv_mask"][j]
        def pred(pic, k):
            return rgb(pic), names[k], bool(k == y[j])
        rows.append([(rgb(x[j]), names[y[j]],None), pred(values["pgd_observed"][j],values["pgd_adv_pred"][j]),
                     (overlay(values["pgd_observed"][j],mask),f"{float(mask.mean()):.1%}",None),
                     pred(values["clean_first"][j],values["clean_predictions"][j,0]),
                     pred(values["adv_first"][j],values["adv_predictions"][j,0]),
                     (values["adv_counts"][j].numpy(),
                      f'{names[values["adv_voted"][j]]}  {int(values["adv_counts"][j].max())}/{count}',
                      bool(values["adv_voted"][j]==y[j]))])
    grid("CIFAR-10   |   作者配置下的单次输出与投票",
         "按投票与首条路径的判对情况分组取首例。末列为各类别得票，深蓝表示最终预测。",
         ["干净图","PGD+EOT","区域及占比","干净图净化","对抗图净化",f"{count} 票分布"], rows, FOLDER/"cifar10.png")
    atomic_json(FOLDER/"cifar10.json",dict(seed=seed, test_indices=indices[ids].tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("mstar","cifar10"))
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.dataset == "mstar":
        mstar()
    else:
        cifar(args.seed, args.eager)
