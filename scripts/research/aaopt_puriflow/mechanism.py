"""Display evidence for the two different mechanisms. Read archived tables only."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.research.aaopt_puriflow.figures import (
    AQUA, BLUE, DATASETS, DOC, GREY, INK, LINES, RED, TEXT, header, records, save, style
)


def initialization():
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8))
    fig.subplots_adjust(left=.1, right=.95, top=.765, bottom=.15, wspace=.28, hspace=.36)
    header(fig, "超分引入的变化在扩散后保留了多少", "上排比较加入 MDSR 前后的图像差异，下排比较干净与受扰输入经过同一方法后的输出差异。",
           "均为三种固定攻击对应的逐图 RMSE 均值，单位为灰度级（0 至 255）。下排越低表示输出越不受这组扰动影响，需结合干净误改判断。")
    paths = [("mdsr", "input"), ("puriflow10","diffpure10"), ("puriflow","diffpure"),
             ("puriflow_iosd","iosd"), ("puriflow_iosd_fixed","iosd_fixed")]
    for j,(ds,label) in enumerate(DATASETS.items()):
        names = ["初值", "SDE 10", "SDE 100" if ds=="cifar10" else "SDE 120","iOSD 5","iOSD 20"]
        effect = {(r["method"],r["reference"]):r for r in records(ds,"effects")}
        response = {r["method"]:r for r in records(ds,"decomposition")}
        x = np.arange(len(paths))
        for i in [0,1]:
            ax = axes[i,j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=LINES, lw=.7)
            if i==0:
                ax.set_title(label, fontsize=14, weight="bold", loc="left")
                bars = ax.bar(x,[float(effect[p]["attack_rms"]) for p in paths], color=BLUE,width=.54)
                ax.bar_label(bars,fmt="%.2f",fontsize=9,padding=2)
                ax.set_ylabel("加超分前后输出差异")
                ax.margins(y=.16)
            else:
                for side,color,desc,shift in ((1,GREY,"无超分",-.17),(0,AQUA,"MDSR",.17)):
                    bars = ax.bar(x+shift, [float(response[p[side]]["response_rmse"]) for p in paths],
                                  color=color,label=desc,width=.32)
                    ax.bar_label(bars,fmt="%.2f",fontsize=8,padding=2)
                ax.legend(frameon=False, loc="upper left",bbox_to_anchor=(0,1.18),ncol=2)
                ax.set_ylabel("受扰响应")
                ax.margins(y=.2)
            ax.set_xticks(x, names)
    save(fig,"initialization")


def direction():
    fig, axes = plt.subplots(2,2,figsize=(12.7,8.2))
    fig.subplots_adjust(left=.095,right=.96,top=.75,bottom=.142,wspace=.25,hspace=.35)
    header(fig,"AAOpt 的残差项把图像推向哪里", "上排为残差下降向量与当前估计偏离输入方向的余弦，下排为每步裁剪后与干净原图的误差。",
           "表 13 固定攻击日程，三种攻击取均值。第 1 步的径向方向未定义，从第 2 步绘制。曲线描述单独的残差项，整体更新还含图像先验和 Adam 动量。")
    lines = [("aaopt_fixed","公开方向",RED,"-"), ("aaopt_paper_fixed","正文方向",AQUA,"-"),
             ("aaopt_prior_fixed","仅图像先验",BLUE,"-"), ("aaopt_zero_fixed","零残差 · 公开",RED,"--"),
             ("aaopt_zero_paper_fixed","零残差 · 正文",AQUA,"--")]
    for j,(ds,label) in enumerate(DATASETS.items()):
        t = records(ds,"trajectory")
        for i,key in enumerate(["radial_cos","rmse"]):
            ax = axes[i,j]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=LINES, lw=.7)
            if i==0:
                ax.set_title(label, fontsize=13, weight="bold",loc="left",pad=6)
                ax.set_ylim(-1.16,1.16)
                ax.set_yticks([-1,-.5,0,.5,1])
                ax.set_ylabel("朝向输入 ← 余弦 → 远离输入")
            else:
                ax.set_ylabel("相对原图的 RMSE")
                ax.set_xlabel("Adam 更新次数")
            for m,name,color,ls in lines:
                if i == 0 and m == "aaopt_prior_fixed":
                    continue
                x = np.arange(2 if i==0 else 1,21)
                y = [np.mean([float(r[key]) for r in t if r["method"]==m and r["route"]!="clean"
                              and int(r["step"])==k]) for k in x]
                ax.plot(x,y,color=color,lw=2 if ls=="-" else 1.15,ls=ls,label=name)
            ax.set_xticks([2 if i==0 else 1,5,10,15,20])
            if j==0 and i==1:
                handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=5,frameon=False,loc="center",bbox_to_anchor=(.51,.829),fontsize=9.8)
    save(fig,"direction")


def steps():
    fig, axes = plt.subplots(1,2,figsize=(12.8,5.8))
    fig.subplots_adjust(left=.085,right=.963,top=.68,bottom=.21,wspace=.25)
    fig.text(.04,.945,"MSTAR 上的五步 ScoreOpt-O 对照",fontsize=17,weight="bold",va="top")
    fig.text(.04,.853,"100 张干净验证图，关闭超分和开启 MDSR 各跑一次。实线与虚线分别对应两个噪声区间。",fontsize=10,color=TEXT)
    rows=records("mstar","validation_iosd")
    for j, ax in enumerate(axes):
        ax.set_title("加入超分" if j else "不加超分", loc="left",weight="bold")
        ax.axhline(0,color=INK,lw=.9,ls=":")
        ax.grid(axis="y",color=LINES,lw=.7)
        for lr, c in ((.1,RED),(.01,AQUA)):
            for noise,high,ls in ((.4,.6,"-"),(.15,.35,"--")):
                data = [r for r in rows if int(r["sr"])==j and float(r["lr"])==lr and float(r["sigma_low"])==noise]
                ax.plot([int(r["step"]) for r in data],[float(r["far_corr"]) for r in data],
                        marker="o",ms=4,color=c,ls=ls,lw=1.8,label=f"lr {lr}   σ {noise} 至 {high}")
        ax.set_ylim(-.8,1.08)
        ax.set_ylabel("远离强亮点的局部相关")
        ax.set_xlabel("Adam 更新次数")
        ax.set_xticks(range(6))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,frameon=False,loc="center",bbox_to_anchor=(.5,.773),fontsize=9.4)
    fig.text(.04,.044,"窗口是否靠近强亮点由原图最亮 1% 像素决定，只用于事后评估。纵轴低于零表示局部亮暗变化与干净图呈反向关系。",fontsize=9.5,color=TEXT)
    save(fig,"sar_steps")


def long_path():
    """Only unperturbed validation chips. No original detail enters a test defense."""
    fig, axes = plt.subplots(2, 2, figsize=(12.7, 8.4))
    fig.subplots_adjust(left=.085, right=.962, top=.758, bottom=.16, wspace=.32, hspace=.51)
    header(fig, "MSTAR 的干净图在优化中发生了什么",
           "100 张验证图，ScoreOpt-O 运行 20 步。学习率 0.01，噪声强度在 0.15 至 0.35 之间均匀采样。",
           "细节为图像减去 3×3 邻域均值。右下图只在干净验证集重组两部分，等幅对照在裁剪前匹配原图细节均方根，未用于测试净化。")
    rows = records("mstar", "validation_path")
    checks = records("mstar", "validation_detail")
    variants = [
        ("final", "直接输出"), ("original_mean", "原图均值"), ("original_detail", "原图细节"),
        ("rescaled_detail", "输出等幅"), ("same_class_detail", "同类等幅"), ("other_class_detail", "异类等幅")
    ]
    series = [
        ("correct", "干净图正确数", "张"),
        ("detail_rms", "局部细节的均方根", "灰度级"),
        ("layer4_rel", "深层特征偏差", "相对 L2"),
    ]
    for sr, name, color in [(0, "无超分", BLUE), (1, "MDSR 初始化", AQUA)]:
        path = [r for r in rows if int(r["sr"]) == sr]
        selected = {r["condition"]:int(r["correct"]) for r in checks if int(r["sr"]) == sr}
        for ax, (metric, title, unit) in zip(axes.flat, series):
            ax.set_title(title, fontsize=12, weight="bold", loc="left")
            ax.set_xlabel("Adam 更新次数", labelpad=3)
            ax.set_ylabel(unit)
            ax.set_xticks([0,5,10,15,20])
            ax.plot([int(r["step"]) for r in path], [float(r[metric]) for r in path],
                    lw=2, marker="o", ms=3, label=name, color=color)
        ax = axes[1,1]
        ax.set_title("局部均值与细节交换后的正确数", fontsize=12, weight="bold", loc="left")
        x = np.arange(len(variants))
        bars = ax.bar(x+.18*(2*sr-1), [selected[k] for k, _ in variants], width=.33,
                      color=color, label=name)
        ax.set_ylim(0, 115)
        ax.bar_label(bars, padding=1, fontsize=9)
        ax.set_xticks(x, [v for k, v in variants], fontsize=9)
        ax.set_ylabel("张")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LINES, lw=.7)
    axes[0,0].set_ylim(0,105)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="center", bbox_to_anchor=(.50,.824), ncol=2)
    save(fig, "sar_long_path")


if __name__ == "__main__":
    style()
    initialization()
    direction()
    steps()
    long_path()
