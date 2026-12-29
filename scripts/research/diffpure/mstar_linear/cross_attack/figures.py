"""Create publication-size, full-denominator figures from the verified text tables."""
from __future__ import annotations

from functools import lru_cache
import math
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from verify import DOC, table, verify_main, verify_extension

DEST=DOC/"figures"
INK="#142f43"
DIM="#466074"
PAPER="#f1f6f8"
RULE="#d0dee4"
G="#087965"
B="#285eab"
R="#be4a2b"
NAMES={"resnet18":"ResNet-18","mobilenet_v1":"MobileNet-v1","vgg19":"VGG-19","vit_tiny_patch16":"ViT-Tiny"}
ATTACKS={"pgd_8_255":"PGD-20","fgsm_8_255":"FGSM","autoattack_8_255":"AutoAttack","cw":"CW","deepfool":"DeepFool"}


@lru_cache(maxsize=40)
def font(size,bold):
    for name in ("msyhbd.ttc" if bold else "msyh.ttc","NotoSansCJK-Regular.ttc","simhei.ttf"):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    raise RuntimeError("Install a Chinese typeface such as Noto Sans CJK")


def text(draw,xy,s,size=21,color=INK,anchor="lm",bold=False):
    draw.text(xy,str(s),font=font(size,bold),fill=color,anchor=anchor)


def page(w,h,title,note):
    img=Image.new("RGB",(w,h),PAPER)
    d=ImageDraw.Draw(img)
    text(d,(48,52),title,38,bold=True)
    text(d,(50,108),note,22,DIM)
    return img,d


def save(img,name):
    DEST.mkdir(parents=True,exist_ok=True)
    img.save(DEST/(name+".png"),optimize=True)


def tile(d,x,y,width,value):
    t=max(0.,min(float(value)/100,1.))
    a=(240,245,247)
    b=(4,104,98)
    color=tuple(round((1-t)*low+t*high) for low,high in zip(a,b))
    d.rounded_rectangle((x+3,y+2,x+width-3,y+41),6,fill=color)
    text(d,(x+width//2,y+21),f"{value:.1f}",21,"white" if t>.58 else INK,"mm",True)


def matrix():
    rows={(v["source"],v["attack"],v["stage"]):v for v in table("readouts") if v["source"]==v["reader"]}
    cols=[("raw","受扰输入"),("noise100","仅加噪"),("matched100","匹配 100"),("weak","弱扣除"),
          ("first","强扣除"),("train_zero","训练标定"),("ddim01","第 1 步"),
          ("ddim10","第 10 步"),("ddim20","第 20 步"),("shared_guided","末图校正")]
    img,d=page(1690,1330,"同一批受扰图，哪些变换让干净线性头重新读出类别？",
               "线性 MSTAR   /   各分类器读取针对自身的固定样本   /   每行同一批 200 张原片   /   表内为准确率（%）")
    d.rounded_rectangle((36,152,1654,1195),18,fill="white",outline=RULE)
    x0,w=362,127
    for first,last,lab,c in ((0,2,"原输入及对照",DIM),(3,5,"单独 100/180 观测",G),(6,9,"标准 180/180 轨迹及配套校正",B)):
        lo=x0+w*first
        hi=x0+w*(last+1)
        text(d,((lo+hi)//2,185),lab,22,c,"mm",True)
        d.line((lo+4,208,hi-4,208),fill=c,width=3)
    text(d,(59,236),"攻击",22,bold=True)
    text(d,(179,236),"来源模型",22,bold=True)
    for j,(_,lab) in enumerate(cols):
        text(d,(x0+(j+.5)*w,236),lab,20,INK,"mm",True)
    for i,(attack,title) in enumerate(ATTACKS.items()):
        top=267+i*183
        text(d,(58,top+70),title,20,INK,bold=True)
        text(d,(59,top+102),"8/255" if i<3 else "L2",18,DIM)
        if i:
            d.line((56,top-5,1630,top-5),fill=RULE,width=1)
        for k,(key,label) in enumerate(NAMES.items()):
            y=top+k*43
            text(d,(179,y+21),label,20)
            for j,(tag,_) in enumerate(cols):
                row=rows[key,attack,tag]
                tile(d,x0+j*w,y,w,int(row["probe"])/2)
    text(d,(51,1239),"每列用相应变换后的 500 张干净训练图拟合线性头，不在评估图上训练。颜色越深，正确率越高。",22,DIM)
    text(d,(51,1282),"弱、强、训练标定三列只改变同一次噪声预测的扣除系数。最右列对完整末图做校正，再用校正图对应的线性头读出。",21,DIM)
    save(img,"matrix")


def panel(d,box,title):
    left,top,right,bottom=box
    d.rounded_rectangle(box,18,fill="white",outline=RULE)
    text(d,(left+25,top+39),title,26,bold=True)
    return left,top,right,bottom


def paired_bars(d,box,title,labels,colors,rows,note):
    left,top,right,bottom=panel(d,box,title)
    for j,lab in enumerate(labels):
        xx=left+211+j*235
        d.rectangle((xx,top+74,xx+21,top+89),fill=colors[j])
        text(d,(xx+31,top+81),lab,19,colors[j],bold=True)
    x=left+206
    span=right-x-95
    n=len(rows)
    for j,(label,values) in enumerate(rows):
        cy=top+132+(bottom-top-235)*j/(n-1)
        text(d,(x-24,cy),label,20,INK,"rm")
        for k,v in enumerate(values):
            sy=cy+21*k-11
            width=span*v/100
            d.rounded_rectangle((x,sy-7,x+span,sy+7),4,fill="#eaf0f3")
            if width>2:
                d.rounded_rectangle((x,sy-7,x+width,sy+7),4,fill=colors[k])
            text(d,(x+span+70,sy),f"{v:.1f}",18,colors[k],"rm",True)
    d.line((left+23,bottom-63,right-23,bottom-63),fill=RULE,width=1)
    text(d,(left+23,bottom-32),note,18,DIM)


def mean_pct(rows,tag):
    return mean(int(row[tag])/int(row["n"])*100 for row in rows)


def mechanism():
    comparisons=[v for v in table("readouts") if v["source"]==v["reader"]]
    controls=table("interventions")
    img,d=page(1650,1320,"类别能稳定读出，取决于干净信息和扰动响应两方面",
               "各图均为正确率（%）。每个条件 200 张，先在同一原片上汇总，再对四种来源和相应攻击等权平均。")
    def acc(stage,tag):
        return mean_pct([row for row in comparisons if row["stage"]==stage],tag)
    def family(stage,linf):
        return [row for row in controls if (row["attack"].endswith("255"))==linf] if stage=="control" else [
            row for row in comparisons if row["stage"]==stage and (row["attack"].endswith("255"))==linf]
    labels=[("raw","原输入"),("noise100","仅加噪"),("weak","弱扣除"),("first","强扣除"),("train_zero","训练标定")]
    paired_bars(d,(37,153,813,680),"01    同一线性头在两路输入上的表现",("干净","受扰"),(B,G),
                [(label,(acc(tag,"probe_clean"),acc(tag,"probe"))) for tag,label in labels],
                "强扣除后干净与受扰之差很小，干净正确率也有所下降。")
    tags=[("original","冻结原头"),("raw_probe","原域线性头"),("centered","只对齐均值"),("probe","同域线性头"),("permuted","打乱训练标签")]
    paired_bars(d,(835,153,1612,680),"02    图像不变，只改变读取方式",("强扣除","训练标定"),(B,G),
                [(label,(acc("first",tag),acc("train_zero",tag))) for tag,label in tags],
                "均值对齐只改平移项，两组均值均来自干净训练图。")
    for j,(flag,title) in enumerate(((True,"03    8/255 的三种固定攻击"),(False,"04    CW 和 DeepFool"))):
        rows=family("control",flag)
        conditions=[("各自实际长度","pixel_frozen","feature_actual"),
                    ("像素差等长","pixel_matched_frozen","pixel_matched_real"),
                    ("深层位移等长","feature_short_frozen","feature_short_actual")]
        paired_bars(d,(37+798*j,702,813+798*j,1195),title,("冻结响应","真实响应"),(R,G),
                    [(name,(mean_pct(rows,k),mean_pct(rows,b))) for name,k,b in conditions],
                    "固定强扣除干净底图和读出，逐原片缩至两路较短长度。")
    text(d,(46,1240),"冻结响应时保留同一个首步干净底图和原始扰动，去掉噪声预测对扰动的变化。深层等长在分类头输入处进行。",21,DIM)
    text(d,(46,1280),"这些离线对照需要配对干净原片，只用于区分幅度和方向，实际推理无法使用。",21,DIM)
    save(img,"mechanism")


def line_plot(d,box,title,labels,series,*,percent=False):
    left,top,right,bottom=panel(d,box,title)
    lo=0 if percent else math.floor(min(0,min(min(v) for _,_,v in series))*4)/4
    hi=100 if percent else math.ceil(max(.1,max(max(v) for _,_,v in series))*4)/4
    x1,x2=left+111,right-77
    y1,y2=top+139,bottom-80
    def xpos(i):
        return round(x1+(x2-x1)*i/(len(labels)-1))
    def ypos(t):
        return round(y2-(y2-y1)*(t-lo)/(hi-lo))
    for i,tag in enumerate(labels):
        text(d,(xpos(i),y2+40),tag,19,DIM,"mm")
    for i in range(5):
        value=lo+(hi-lo)*i/4
        y=ypos(value)
        d.line((x1-10,y,x2+10,y),fill=RULE,width=2)
        text(d,(x1-23,y),f"{value:.0f}%" if percent else f"{value:.2f}",18,DIM,"rm")
    if lo<0<hi:
        d.line((x1-10,ypos(0),x2+10,ypos(0)),fill=DIM,width=2)
    for i,(name,col,values) in enumerate(series):
        xx=left+33+220*i
        d.line((xx,top+87,xx+31,top+87),fill=col,width=5)
        text(d,(xx+41,top+87),name,19,col,bold=True)
        point=[(xpos(j),ypos(v)) for j,v in enumerate(values)]
        d.line(point,fill=col,width=5,joint="curve")
        for x,y in point:
            d.ellipse((x-6,y-6,x+6,y+6),fill=col,outline="white",width=1)


def noise():
    img,d=page(1650,1305,"固定网络提示和扣除系数，只改变实际加噪量",
               "首步估计均使用同一 U-Net 的 180 档。横轴是实际加噪档，0 表示不额外加噪，180 表示与网络提示相匹配。")
    values=table("supplement")
    changes=table("noise_levels")
    spectrum=table("spectrum")
    levels=("q0","q60","first","q140","ddim01")
    labels=("0","60","100","140","180")
    for j,(title,targets) in enumerate((("三种 8/255 攻击",list(ATTACKS)[:3]),("CW 和 DeepFool",list(ATTACKS)[3:]))):
        def curve(rows,tag,*,lower=None,scale=1.):
            return [scale*mean(float(v[tag]) for v in rows if v["stage"]==stage and v["attack"] in targets
                              and (lower is None or float(v["lower"])==lower)) for stage in levels]
        left=37+j*798
        line_plot(d,(left,152,left+776,673),title+"    /    线性读出准确率",labels,
                  [("变换后干净图",B,curve(values,"clean",scale=.5)),
                   ("变换后受扰图",G,curve(values,"probe",scale=.5))],percent=True)
        line_plot(d,(left,696,left+776,1190),title+"    /    裁剪前的有符号投影",labels,
                  [("全频段",INK,curve(changes,"gain")),("低频",B,curve(spectrum,"gain",lower=0.)),
                   ("高频",R,curve(spectrum,"gain",lower=.25))])
    text(d,(47,1233),"全频段对每张非零输入差求投影系数后取平均。分频段按输入差能量加权，再对每组取平均。负值表示原扰动方向分量反号。",20,DIM)
    text(d,(47,1271),"低频为径向空间频率小于 1/16 周期/像素，高频为至少 1/4 周期/像素。各离散档位等距展示，连线仅用于读图。",20,DIM)
    save(img,"noise")


if __name__=="__main__":
    verify_extension(*verify_main())
    matrix()
    mechanism()
    noise()
