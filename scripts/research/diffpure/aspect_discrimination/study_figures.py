"""Generate thesis analysis diagrams entirely from the archived CSVs. Requires Pillow."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT/"docs/research/diffpure/aspect_discrimination"
DATA = DOC/"results"
DEST = DOC/"figures"
INK = "#15334a"
SUB = "#4b6578"
TEAL = "#007a74"
ORANGE = "#bc5321"
BLUE = "#2d65b0"
SLATE = "#697d8b"
LIGHT = "#e3ebef"
PALE = "#f3f7f8"
DIM = "#b6c5ce"


def rows(file):
    with (DATA/(file+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=None)
def font(pt,bold):
    candidates = [Path("C:/Windows/Fonts")/("msyhbd.ttc" if bold else "msyh.ttc"),
                  Path("/usr/share/fonts/opentype/noto")/("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")]
    path = next((p for p in candidates if p.is_file()),None)
    if path is None:
        raise FileNotFoundError("Microsoft YaHei or Noto Sans CJK required")
    return ImageFont.truetype(str(path),pt)


class Figure:
    def __init__(self,chapter,title,note,h=1010,w=1720):
        self.im = Image.new("RGB",(w,h),"white")
        self.draw = ImageDraw.Draw(self.im)
        self.w,self.h = w,h
        self.draw.rectangle([0,0,w,10],fill=TEAL)
        self.text(64,55,chapter,25,TEAL,True)
        self.text(64,117,title,47,INK,True)
        self.text(66,180,note,26,SUB)
        self.line(64,221,w-64,221,DIM,2)

    def text(self,x,y,s,size=24,color=INK,bold=False,anchor="lm"):
        self.draw.text((round(x),round(y)),str(s),fill=color,font=font(size,bold),anchor=anchor)

    def line(self,x,y,z,u,c=LIGHT,width=2):
        self.draw.line((x,y,z,u),fill=c,width=width)

    def dot(self,x,y,color,r=7):
        self.draw.ellipse((x-r,y-r,x+r,y+r),fill=color)

    def legend(self,x,y,label,color):
        self.line(x,y,x+32,y,color,6)
        self.dot(x+16,y,color,7)
        self.text(x+45,y,label,24)

    def footer(self,line1,line2):
        y = self.h-126
        self.draw.rectangle([0,y,self.w,self.h],fill=PALE)
        self.text(64,y+38,line1,26,INK,True)
        self.text(64,y+87,line2,23,SUB)

    def save(self,name):
        DEST.mkdir(parents=True,exist_ok=True)
        self.im.save(DEST/(name+".png"),optimize=True)


def trajectory():
    fig = Figure("01    机制定位     /     MSTAR SOC · BMP2",
                 "20 步 DDIM 能拉回多少 BMP2 判别信息？",
                 "同一批 195 张 BMP2，逐步评估当前的干净图估计。分类头与扩散模型保持冻结。")
    series = (("clean","干净输入",TEAL),("pgd","固定 PGD",ORANGE),("autoattack","固定 AA",BLUE))
    data = [r for r in rows("trajectory") if r["subset"]=="BMP2"]
    for i,(_,label,color) in enumerate(series):
        fig.legend(1015+207*i,250,label,color)
    for i,(key,title,low,high,ticks) in enumerate((
            ("correct","判对张数",0,160,[0,40,80,120,160]),
            ("gap","BMP2 与 T72 的平均分类分数差",-35,10,[-30,-20,-10,0,10]))):
        x0,y0 = 135+i*823,364
        x1,y1 = x0+562,768
        fig.text(x0-68,305,title,30,INK,True)
        xx = lambda step:x0+(step-1)/19*(x1-x0)
        yy = lambda v:y1-(v-low)/(high-low)*(y1-y0)
        for t in ticks:
            fig.line(x0,yy(t),x1,yy(t),SLATE if t==0 else LIGHT,2)
            fig.text(x0-18,yy(t),t,23,SUB,anchor="rm")
        for step in (1,5,10,15,20):
            fig.text(xx(step),803,step,24,SUB,anchor="mm")
        fig.text((x0+x1)/2,848,"DDIM 步数",23,SUB,anchor="mm")
        for route,_,color in series:
            values = [float(r[key]) for r in data if r["route"]==route]
            if len(values)!=20:
                raise ValueError("Missing trajectory")
            pts = [(xx(step+1),yy(v)) for step,v in enumerate(values)]
            fig.draw.line(pts,fill=color,width=5,joint="curve")
            for j in (0,4,9,14,19):
                fig.dot(*pts[j],color,6)
            end = values[-1]
            delta = (0 if route=="clean" else 19 if (route=="pgd")==bool(i) else -19)
            if i==0 and route!="clean":
                delta = -16 if route=="pgd" else 17
            fig.line(x1,yy(end),x1+20,yy(end)+delta,color,2)
            fig.text(x1+24,yy(end)+delta,f"{end:.2f}" if i else str(int(end)),25,color,True)
    fig.footer("20 步内曾经判对的 BMP2，最终全部判对。提前停止无法额外救回这一批 BMP2。",
               "右图为分类头的 BMP2 logit 减 T72 logit。负值意味着更偏向 T72，不代表车辆本身发生了类别变化。")
    fig.save("trajectory_bmp2")


def replication():
    fig = Figure("02    图像端消融     /     每个种子均评估 2,425 张 SOC 图像",
                 "近方位正例没有稳定胜过随机同车正例",
                 "每个点是相同初始化与训练样本顺序下的配对差。正数代表近方位正例占优。",h=1080)
    fig.legend(65,266,"初始 3 个种子",BLUE)
    fig.legend(330,266,"新增 7 个种子",TEAL)
    fig.text(660,266,"黑色菱形为十个种子的平均差，单位为百分点",24,SUB)
    methods = (("near","方位匹配负例"),("near_free","普通困难负例"),
               ("near_pos","仅正例与分类损失"),("near_spatial","空间特征教师"))
    data = rows("extra_seeds")
    for j,(route,title) in enumerate((("pgd","固定 PGD-20"),("aa","固定 AutoAttack"))):
        start = 377+j*650
        xx = lambda v:start+(v+2)*122
        fig.text(xx(0),333,title,29,INK,True,"mm")
        for v in (-2,-1,0,1,2):
            fig.line(xx(v),380,xx(v),864,SLATE if v==0 else LIGHT,3 if v==0 else 2)
            fig.text(xx(v),895,str(v) if v<=0 else "+"+str(v),23,SUB,anchor="mm")
        fig.text(xx(2)+77,333,"均值",23,SUB,True,"mm")
        for i,(name,label) in enumerate(methods):
            cy = 439+i*120
            if j==0:
                fig.text(66,cy,label,27,INK,True)
            vals = [r for r in data if r["stage"]=="test" and r["route"]==route and
                    r["method"]==name and r["ref"]==name.replace("near","same")]
            if len(vals)!=10:
                raise ValueError("Expected ten seeds")
            avg = sum(float(r["delta_pp"]) for r in vals)/10
            fig.line(xx(-2),cy,xx(2),cy,LIGHT,2)
            for k,r in enumerate(sorted(vals,key=lambda v:int(v["seed"]))):
                x = xx(float(r["delta_pp"]))
                fig.dot(x,cy+(-31+11*k if k<3 else 10+9*((k-3)%4)),BLUE if k<3 else TEAL,7)
            x = xx(avg)
            fig.draw.polygon([(x-11,cy),(x,cy-11),(x+11,cy),(x,cy+11)],fill=INK)
            fig.text(xx(2)+77,cy,f"{avg:+.2f}",26,INK,True,"mm")
    fig.footer("普通困难负例下，前三个种子在 PGD 上平均高 0.74 个百分点，新七个种子变为低 0.07 个百分点。",
               "仅改变正例规则，每次保持负例抽样和训练预算一致。攻击输入来自同一 ResNet-18 的固定缓存。")
    fig.save("positive_replication")


def comparison():
    fig = Figure("03    独立判别器     /     输入中心 48 × 48 · 预算 8/255",
                 "方位模板的收益主要出现在同车测试",
                 "下图是无扩散判别器的最坏情况正确率。每张图都单独核验过预算内的判别边界或具体错例。",h=1080)
    datasets = (("test","SOC",2425),("vv","VV",3569),("dep30","30° 俯仰角",1151),("cv","CV",2710))
    items = (("angle",None,"方位模板",TEAL),("angle",8,"方位模板 + 间隔训练",BLUE),
             ("pixels_kpp",8,"像素聚类 + 间隔训练",ORANGE),("texture_balanced",8,"亮暗聚类 + 间隔训练",SLATE))
    baseline,trained = rows("appearance_results"),rows("margin_verified")
    for j,(_,_,label,color) in enumerate(items):
        fig.legend([66,347,772,1195][j],266,label,color)
    yy = lambda v:795-v*5.45
    for v in (0,20,40,60,80):
        fig.line(130,yy(v),1652,yy(v),DIM if v==0 else LIGHT,2)
        fig.text(109,yy(v),str(v)+"%",22,SUB,anchor="rm")
    for j,(stage,title,n) in enumerate(datasets):
        x = 321+j*379
        for i,(bank,radius,label,color) in enumerate(items):
            if radius is None:
                row, = [r for r in baseline if r["method"]==bank and r["stage"]==stage and r["subset"]=="all"]
            else:
                row, = [r for r in trained if r["bank"]==bank and r["stage"]==stage and
                        r["subset"]=="all" and int(r["radius"])==radius]
            if int(row["open"]) or int(row["n"])!=n:
                raise ValueError("Unresolved margin")
            v = float(row["lower"])
            xt = x+(i-1.5)*80
            fig.draw.rectangle([xt-28,yy(v),xt+28,yy(0)-1],fill=color)
            fig.text(xt,yy(v)-23,f"{v:.1f}",23,color,True,"mm")
        fig.text(x,842,title,27,INK,True,"mm")
        fig.text(x,888,f"{n:,} 张",22,SUB,False,"mm")
    fig.footer("SOC 每类仅一辆训练车。换车或换俯仰角后，训练组内的最坏间隔改善没有稳定保留。",
               "四组均维持十分类。VV 含 BMP2 和 T72，30° 包含四类，CV 只含 T72。不同组的类别构成不相同。")
    fig.save("template_transfer")


def replay():
    fig = Figure("05    局部改动回放     /     SOC · 2,425 张 · 初始化 8101",
                 "同一份图像改动，换个位置后还能改对几张？",
                 "对固定 PGD 输入，保留同一张 DDIM 终点和原 ResNet。柱长按同一批图中改对与改错的张数绘制。",h=1130)
    data = [r for r in rows("edit_measurements") if r["route"]=="pgd" and r["subset"]=="all"]
    sections = (("image_near_8101","近方位训练"),("image_same_8101","随机同车训练"),
                ("reference_angle","训练参考校正"))
    modes = (("full","全部改动"),("center","仅中心"),("outer","仅外围"),
             ("matched_center","等强中心"),("matched_outer","等强外围"),
             ("shifted","平移改动"),("constant","训练均值"))
    for j,(model,title) in enumerate(sections):
        x = 331+j*494
        fig.text(x+100,284,title,30,INK,True,"mm")
        fig.text(x-80,344,"改错",23,ORANGE,True,"mm")
        fig.text(x+52,344,"改对",23,TEAL,True,"mm")
        fig.text(x+288,344,"净改对",23,SLATE,True,"mm")
        for i,(mode,name) in enumerate(modes):
            y = 409+i*85
            if i==3:
                fig.draw.rectangle((x-141,y-40,x+340,y+124),fill=PALE)
            if j==0:
                fig.text(68,y,name,25,INK,True)
            row, = [r for r in data if r["method"]==model and r["edit"]==mode]
            a,b = (int(float(row[k])) for k in ("harmed","saved"))
            if not (0<=a<160 and 0<=b<405 and int(row["n"])==2425):
                raise ValueError("Incorrect bar scale or incomplete edit audit")
            for val,c,sign,anchor in ((a,ORANGE,-1,"rm"),(b,TEAL,1,"lm")):
                end = x+sign*.49*val
                if val:
                    fig.line(x,y,end,y,c,22)
                fig.text(end+sign*10,y,val,22,c,False,anchor)
            fig.text(x+288,y,f"{b-a:+d}",25,INK,True,"mm")
        fig.line(x,375,x,962,SLATE,2)
    fig.footer("近方位校正净改对 258 张。将改动循环平移 32 像素后只剩 7 张，改用训练集平均改动后为 28 张。",
               "等强组逐图配平两个区域的改动范数。中心窗是位置代理，无法准确分离车辆、阴影和背景。所有行均使用 CPU 回放。")
    fig.save("edit_replay")


def angular_gap():
    fig = Figure("06    方位与类别     /     静态模板 · 最坏间隔训练 · 同车型和方位配平",
                 "匹配到近方位，为什么仍会判错？",
                 "先按十类打分，再对真类别中得分最高的分组核对方位。图中方位角误差的阈值为 15°。",h=1080)
    data = rows("angle_diagnostic")
    panels = (("vv_change_vehicle_15","换车，俯仰角仍为 15°","原车","新车","BMP2、T72，7 辆新车"),
              ("soc_same_vehicle_15_30","同车，改变俯仰角","15°","30°","2S1、BRDM2、ZSU234，3 辆原车"))
    for j,(key,heading,ref,new,scope) in enumerate(panels):
        left = 68+j*815
        fig.text(left,278,heading,31,INK,True)
        fig.text(left,328,scope,24,SUB)
        fig.legend(left,394,ref,BLUE)
        fig.legend(left+167,394,new,ORANGE)
        for k,(field,label,unit) in enumerate((("near","近方位命中率",100),
                                               ("robust_given_near","其中预算内始终正确",100),
                                               ("gap","平均干净类别间隔",1))):
            cy = 486+k*159
            fig.text(left,cy,label,25,INK,True)
            base = left+290
            fig.line(base,cy-18,base,cy+83,SLATE)
            for i,side in enumerate(("ref","target")):
                row, = [r for r in data if r["comparison"]==key and r["stage"]==side]
                value = float(row[field])
                width = round(value*(350 if unit==100 else 300))
                color = ORANGE if i else BLUE
                text = f"{value*100:.1f}%" if unit==100 else f"{value:.3f}"
                y = cy+i*57
                fig.line(base,y,base+width,y,color,32)
                fig.text(base+width+12,y,text,24,color,True)
            if unit==1:
                fig.text(left,cy+56,"真类最高分减异类最高分",20,SUB)
    fig.footer("同车改俯仰角后，近方位命中率仍有 95.7%。在这些样本里，预算内始终正确的比例只剩 13.7%。",
               "每个方位扇区、每辆车和每类依次等权。标签与方位只用于事后分析。最下面两条柱形为分数差，前两行均为百分数。")
    fig.save("angle_gap")


def whitebox():
    primary = {r["method"]:r for r in rows("adaptive_ce_eot2_n100_b20/summary")}
    strong = {r["method"]:r for r in rows("adaptive_margin_eot4_n100_b20/summary")}
    items = (("ddim","原 DDIM"),
             ("image_near_8101","图像 · 近方位"),("image_same_8101","图像 · 随机同车"),
             ("clf_near_8101","分类器 · 近方位"),("clf_same_8101","分类器 · 随机同车"),
             ("reference_angle","图像 · 方位参考"),("reference_texture_balanced","图像 · 亮暗参考"),
             ("fusion_angle","原图模板 + DDIM 概率"),("post_angle","DDIM 后 · 方位模板"),
             ("post_pixels_kpp","DDIM 后 · 像素聚类"),("post_texture_balanced","DDIM 后 · 亮暗聚类"))
    fig = Figure("07    整链重评     /     首批 100 张 · 每类 10 张 · 预算 8/255",
                 "攻击直接针对防御链后，还能判对多少张？",
                 "各模型使用同一批样本。固定输入针对原 ResNet 生成。整链分别求输入梯度，另取 5 次噪声平均分类分数。",h=1390)
    legend = (("pgd","固定 PGD",SLATE),("adaptive","整链 CE · EOT2",BLUE),
              ("strong","整链 margin · EOT4",ORANGE))
    for i,(_,label,color) in enumerate(legend):
        fig.legend(68+(0,300,667)[i],273,label,color)
    fig.text(1620,273,"单位为判对张数",23,SUB,False,"rm")
    xx = lambda value:408+8.6*value
    for v in range(0,101,20):
        fig.line(xx(v),374,xx(v),1207,LIGHT)
        fig.text(xx(v),344,v,23,SUB,False,"mm")
    for k,name in enumerate(("固定","CE","margin")):
        fig.text(1365+k*115,344,name,24,legend[k][2],True,"mm")
    for i,(k,label) in enumerate(items):
        if primary[k]["n"]!=strong[k]["n"] or int(primary[k]["n"])!=100:
            raise ValueError("Mismatched primary cohort")
        if any(primary[k][z]!=strong[k][z] for z in ("clean","pgd","aa")):
            raise ValueError("Fixed predictions changed")
        center = 415+i*75
        if i in (1,3,5,7):
            fig.line(64,center-38,1653,center-38,DIM,1)
        fig.text(65,center,label,24,INK,i in (0,7,8))
        for j,n in enumerate((primary[k]["pgd"],primary[k]["adaptive"],strong[k]["adaptive"])):
            cy = center+(j-1)*16
            fig.line(xx(0),cy,xx(int(n)),cy,legend[j][2],10)
            fig.text(1365+j*115,center,n,26,legend[j][2],True,"mm")
    fig.footer("前七行使用 ResNet 判别。后四行更换了判别规则，应与各自去掉 DDIM 的模板对照。",
               "CE 与 margin 两列同时改变了损失函数和噪声采样数。均为有限步搜索后的判对数，不能用作整个扰动预算内的保证。")
    fig.save("fixed_vs_adaptive")


if __name__=="__main__":
    trajectory()
    replication()
    comparison()
    replay()
    angular_gap()
    whitebox()
