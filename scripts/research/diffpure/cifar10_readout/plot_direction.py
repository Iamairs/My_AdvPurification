"""Render the contrast from the two archived tables without model dependencies."""
import csv
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]/"docs/research/diffpure/cifar10_readout/direction"


def lookup(name):
    with (ROOT/(name+".csv")).open(encoding="utf8") as stream:
        return {(r["model"],r["method"],r.get("space")):r for r in csv.DictReader(stream)
                if r["split"]=="main" and r["attack"]=="all"}


def plot():
    accuracy = lookup("accuracy")
    angles = lookup("angles")
    image = Image.new("RGB",(1520,828),"#f5f7fa")
    ink,muted,blue,orange,teal = "#142d44","#50657a","#2b60b9","#b34d19","#00786d"
    draw = ImageDraw.Draw(image)
    def text(x,y,value,size=24,color=ink,bold=False,anchor="lm"):
        font = ImageFont.truetype(os.getenv("PLOT_FONT_BOLD" if bold else "PLOT_FONT",
                                             "msyhbd.ttc" if bold else "msyh.ttc"),size)
        draw.text((x,y),value,font=font,fill=color,anchor=anchor)
    text(48,58,"CIFAR-10   /   深层位移对齐，图像外推的收益随起点变化",40,bold=True)
    text(50,120,"预训练 VP  ·  DDIM-20  ·  冻结 ResNet-18  ·  200 张原图 × 3 种固定攻击 × 2 组噪声",25,muted)
    for x in (40,774):
        draw.rounded_rectangle((x,172,x+706,718),20,fill="white")
    text(68,220,"末图位移与真实修正方向的余弦",28,bold=True)
    text(802,220,"相对末图的准确率变化（百分点）",28,bold=True)
    for x,label,col in [(70,"像素",orange),(235,"深层特征",blue),(805,"图像前进 3 灰度",teal),(1115,"特征外推 50%",blue)]:
        draw.rectangle((x,267,x+18,285),fill=col)
        text(x+28,275,label,22,col)
    for t in (0,.25,.5,.75,1):
        x = 166+475*t
        draw.line((x,319,x,638),fill="#dbe3ea",width=2)
        text(x,669,f"{t:g}",19,muted,anchor="mm")
    for t in (0,10,20,30,40):
        x = 937+t*11.8
        draw.line((x,319,x,638),fill=muted if not t else "#dbe3ea",width=2)
        text(x,669,str(t),19,muted,anchor="mm")
    for j,level in enumerate((40,100,180)):
        tag = "mirror_"+str(level)
        y = 367+110*j
        for x in (68,801):
            text(x,y,f"{level} 档",23,bold=True)
        for dy,space,c in [(-20,"pixel",orange),(20,"deep",blue)]:
            value = float(angles[tag,"final",space]["cos"])
            x = 166+475*value
            draw.rectangle((166,y+dy-10,x,y+dy+10),fill=c)
            text(x+9,y+dy,f"{value:.3f}",21,c)
        for dy,method,c in [(-20,"forward",teal),(20,"feature0.5",blue)]:
            row = accuracy[tag,method,None]
            mid,lo,hi = [float(row[k]) for k in ("delta_pp","lo","hi")]
            x,l,r = [937+v*11.8 for v in (mid,lo,hi)]
            draw.line((l,y+dy,r,y+dy),fill=c,width=4)
            draw.ellipse((x-7,y+dy-7,x+7,y+dy+7),fill=c)
            text(r+11,y+dy,f"{mid:+.2f}",21,c)
    text(50,770,"方向统计排除零扰动。右图横线为按原图配对重抽的 95% 区间。特征外推只改变分类分数，不生成图像。",22,muted)
    image.save(ROOT/"contrast.png")


if __name__=="__main__":
    plot()
