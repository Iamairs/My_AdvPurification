"""Five preassigned full-field rows. Recheck classifier logits before exporting any thumbnails."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from PIL import Image

ROOT=Path(__file__).resolve().parents[5]
sys.path.insert(0,str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, json_hash, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import resources, inference
from advpur.research.diffpure.mstar_linear.cross_attack import analysis as an, engine as e, protocol as p
from advpur.research.diffpure.mstar_linear.cross_attack import restore, response as r
import figures as fig


@torch.no_grad()
def collect(cfg,device):
    s=an.Study(cfg,("first","shared"))
    bundle=p.load(cfg)
    model,net=inference.load_trained("shared",device)
    readers=e.readers(bundle,net,device)
    paths=restore.Guided("shared",model,device)
    observer=r.Observation(model.purifier,bundle["identity"]["train"]["training_gain"],bundle["train"].clean,device)
    test=bundle["test"]
    classes=s.ids["classes"]
    noise=p.field(test.clean,p.TEST_SEED,device)
    sl=slice(0,10)
    entries,images=[],{}
    # First five labels, in the committed chip order. Never search for a successful example.
    for i,attack in enumerate(p.ATTACKS):
        key=p.READERS[i%4]
        route=key,attack
        source,_=p.examples(bundle,*route)
        x,z=source[sl].to(device),noise[sl].to(device)
        inp,_=observer.render(("raw","noise100","weak","train_zero","first"))(sl,x,z)
        output,_=paths.render(key,"test")(sl,x,z)
        views={"clean":test.clean[sl].to(device),**inp,
               "ddim01":output["ddim01"],"ddim20":output["ddim20"],
               "guided":output[restore.assisted("shared",key)]}
        for name,img in views.items():
            stage=restore.assisted("shared",key) if name=="guided" else ("raw" if name=="clean" else name)
            phase="shared" if name in ("ddim01","ddim20","guided") else "first"
            item=an.CLEAN if name=="clean" else route
            original=s.output(item,stage,key,"original",phase)[sl]
            probe=s.output(item,stage,key,"probe",phase)[sl]
            pred=readers[key](img).argmax(1).cpu()
            rmse=(img-test.clean[sl].to(device)).flatten(1).square().mean(1).sqrt()*255
            torch.testing.assert_close(rmse.cpu(),s.items[phase][item]["stages"][stage]["metrics"]["rmse"][sl],
                                       rtol=0,atol=0)
            if not torch.equal(pred,original):
                raise ValueError("Displayed example differs from the scored images")
            images[i,name]=Image.fromarray((255*img[i,0]).round().byte().cpu().numpy())
            entries.append(dict(index=i,id=test.ids[i],source=key,attack=attack,stage=name,label=classes[i],
                                original=classes[int(original[i])],probe=classes[int(probe[i])],rmse=float(rmse[i])))
        print("replayed",key,attack,test.ids[i],flush=True)
    return entries,images,json_hash(s.ids)


def draw(entries,images):
    data={(v["index"],v["stage"]):v for v in entries}
    names=dict(clean="干净原片",raw="受扰输入",noise100="加噪 100",weak="弱扣除",first="强扣除",
               train_zero="训练标定",ddim01="DDIM 第 1 步",ddim20="DDIM 末图",guided="配套校正图")
    canvas,d=fig.page(1920,1610,"同一原片的真实处理结果和两种判别",
                      "每行取预先确定的一张原片。灰度统一映射 0–1，没有单图增强或中心裁剪。图下第一行为冻结原头，第二行为同域干净线性头。")
    fig.text(d,(55,177),"来源和真值",23,bold=True)
    for j,title in enumerate(names.values()):
        fig.text(d,(315+j*184,177),title,21,fig.INK,"mm",True)
    for i in range(5):
        y=211+263*i
        d.rounded_rectangle((37,y-5,1883,y+248),15,fill="white",outline=fig.RULE)
        row=data[i,"raw"]
        fig.text(d,(55,y+37),fig.NAMES[row["source"]],20,bold=True)
        fig.text(d,(55,y+78),fig.ATTACKS[row["attack"]],21)
        fig.text(d,(55,y+123),"真值  "+row["label"],19,fig.B,bold=True)
        fig.text(d,(55,y+187),"原分类头",19,fig.DIM)
        fig.text(d,(55,y+223),"线性探针",19,fig.DIM)
        for j,name in enumerate(names):
            item=data[i,name]
            xx=315+j*184
            canvas.paste(images[i,name].resize((158,158),Image.Resampling.NEAREST),(xx-79,y+9))
            for k,head in enumerate(("original","probe")):
                label=item[head]
                correct=label==row["label"]
                fig.text(d,(xx,y+187+36*k),label,20,fig.G if correct else fig.R,"mm",True)
    fig.text(d,(48,1557),"绿色为正确，红色为错误。图中灰度已量化供显示，两行预测都来自量化前的浮点图。100/180 观测和 180/180 的 DDIM 轨迹各自计算。",21,fig.DIM)
    fig.save(canvas,"examples")


if __name__=="__main__":
    if torch.cuda.device_count()!=1:
        raise SystemExit("Expose one GPU only")
    cfg=resources.configuration()
    torch.set_num_threads(3)
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32"),sdpa_kernel(SDPBackend.MATH):
        entries,images,protocol=collect(cfg,torch.device("cuda:0"))
    draw(entries,images)
    atomic_json(p.TABLES/"examples.json",dict(protocol=protocol,table=an.save("examples",entries),
                code=e.code(__file__,fig.__file__),image=file_hash(fig.DEST/"examples.png")))
