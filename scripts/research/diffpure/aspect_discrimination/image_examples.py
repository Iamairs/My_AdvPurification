"""Render matched chip examples and quantify whether the three corrections really edit pixels."""
from __future__ import annotations
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from PIL import Image

from paths import DOC, classifier, init, source
from data import evaluation,write_rows
from reference_eval import restore
from systems import resolve_system
from study_figures import Figure,INK,TEAL,ORANGE,SUB,PALE,LIGHT,rows

METHODS = ("image_near_8101","image_same_8101")


def select():
    candidates = [r for r in rows("pred_test") if r["route"]=="pgd"]
    other = {r["sample"]:r for r in rows("reference_pred") if r["stage"]=="test" and r["route"]=="pgd"}
    for r in candidates:
        r["ref"] = other[r["sample"]]["angle"]
        r["pattern"] = "".join(str(int(r[k]==r["label"])) for k in ("ddim",*METHODS,"ref"))
    settings = [("两组都救回","0110",True),("只近方位救回","0100",True),
                ("只随机组救回","0010",True),("始终错误","0000",True),
                ("参考单独救回","0001",False),("近方位误改","1011",False)]
    picks = []
    for title,pattern,bmp in settings:
        keep = sorted([r for r in candidates if r["pattern"]==pattern and (not bmp or r["label"]=="1")],
                      key=lambda r:r["sample"])
        chosen = keep[len(keep)//2]
        picks.append((title,len(keep),chosen))
    summary = []
    for sub,bmp in (("SOC",False),("BMP2",True)):
        c = Counter(r["pattern"] for r in candidates if not bmp or r["label"]=="1")
        for pattern,n in sorted(c.items()):
            summary.append(dict(subset=sub,ddim=pattern[0],near=pattern[1],same=pattern[2],
                                reference=pattern[3],count=n))
    write_rows(DOC/"example_counts.csv",summary)
    return picks


def chip(v,heat=False):
    x = v.detach().cpu().numpy().squeeze()
    if heat:
        f = np.clip(x*255/8,-1,1)
        c1 = np.array([30,102,174])
        c2 = np.array([200,77,30])
        rgb = np.where(f[:,:,None]>0,c2,c1)
        img = np.rint(245+(rgb-245)*np.abs(f[:,:,None])).astype(np.uint8)
    else:
        img = np.rint(np.clip(x,0,1)*255).astype(np.uint8)
    return Image.fromarray(img).convert("RGB").resize((206,206),Image.Resampling.NEAREST)


@torch.no_grad()
def run():
    init("cpu",.1)
    spec = source()
    labels = spec["classifier"]["classes"]
    data = evaluation(spec)
    picks = select()
    ix = [data["ids"].index(row["sample"]) for _,_,row in picks]
    base = classifier(spec,"cpu")
    near,same = [resolve_system(n,spec,base,"cpu")[1] for n in METHODS]
    rec = restore("angle",spec,"cpu")[0]
    z = data["pgd"][ix]
    x = data["raw_pgd"][ix]
    imgs = [data["raw"][ix],x,z,near(z),same(z),rec(x,z)]
    original = {r["sample"]:int(r["prediction"]) for r in rows("feature_images") if r["route"]=="raw"}
    decisions = [base(v).argmax(1).tolist() for v in imgs]
    fig = Figure("04    真实图像对照     /     固定 PGD-20 · 训练种子 8101",
                 "同一张净化图，三种图像校正分别改变了什么？",
                 "六列图像使用同一原始灰度范围。最后一列是近方位校正减去 DDIM 终点，橙色为变亮，蓝色为变暗。",
                 h=2040,w=1960)
    headers = ("原图","固定 PGD","DDIM","近方位","随机同车","参考校正","近方位改动")
    for j,k in enumerate(headers):
        fig.text(402+j*236,268,k,28,INK,True,"mm")
    records = []
    for i,(title,count,row) in enumerate(picks):
        sid = row["sample"]
        y = int(row["label"])
        yy = 308+i*268
        if i%2==0:
            fig.draw.rectangle((30,yy-8,1924,yy+250),fill=PALE)
        fig.text(52,yy+44,title,28,INK,True)
        fig.text(52,yy+99,"真值  "+labels[y],24,TEAL,True)
        fig.text(52,yy+151,Path(sid).stem,22,SUB)
        fig.text(52,yy+200,f"本组 {count} 张",21,SUB)
        pred = [v[i] for v in decisions]
        expected = [original[sid],pred[1],*[int(row[k]) for k in ("ddim",*METHODS,"ref")]]
        if pred!=expected:
            raise ValueError("Stored and rendered predictions differ on "+sid)
        for j,v in enumerate(imgs):
            xx = 402+j*236
            fig.im.paste(chip(v[i]),(xx-103,yy))
            fig.text(xx,yy+231,labels[pred[j]],23,TEAL if pred[j]==y else ORANGE,True,"mm")
        xx = 402+6*236
        edit = imgs[3][i]-z[i]
        rms = float((edit*255).square().mean().sqrt())
        fig.im.paste(chip(edit,True),(xx-103,yy))
        fig.text(xx,yy+231,f"RMS  {rms:.2f}",22,INK,True,"mm")
        records.append(dict(sample=sid,pattern=row["pattern"],count=count,truth=y,
                            **dict(zip(("raw","pgd","ddim","near","same","reference"),pred)),
                            rms=rms,max_edit=float((edit*255).abs().max())))
    fig.footer("图下注明固定 ResNet-18 的预测，绿色为正确，橙色为错误。改动图统一显示 −8 到 +8 灰度级。",
               "前四行只看 BMP2，末两行取全部车型。按四个结果的正误分组后取文件名排序的中位样本，不能以例图估计总体准确率。")
    write_rows(DOC/"examples.csv",records)
    fig.save("image_comparison")
    print(records)


if __name__=="__main__":
    run()
