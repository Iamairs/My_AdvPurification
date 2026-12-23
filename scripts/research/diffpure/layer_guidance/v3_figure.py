"""Build the mechanism figure directly from the archived paired counts."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from v3_cache import DEST
from v3_cohort import read_rows


def main():
    font = next((p for p in ("C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc") if Path(p).exists()),None)
    if not font:
        raise RuntimeError("Requires Microsoft YaHei or Noto Sans CJK")
    scale = 2
    canvas = Image.new("RGB",(1440*scale,1000*scale),"#f2f5f7")
    draw = ImageDraw.Draw(canvas)
    navy, blue, green, orange, muted = "#173044","#2962ad","#037864","#ba5029","#526774"

    def label(x,y,msg,size=20,color=navy,anchor="lm"):
        draw.text((scale*x,scale*y),msg,font=ImageFont.truetype(font,size*scale),fill=color,anchor=anchor)

    def line(x,y,end,b,color,width=2):
        draw.line((x*scale,y*scale,end*scale,b*scale),fill=color,width=width*scale)

    def box(x,y,r,b,fill,radius=14):
        draw.rounded_rectangle((x*scale,y*scale,r*scale,b*scale),radius=scale*radius,fill=fill)

    label(45,50,"引导何时纠错，何时误改？",36)
    label(45,103,"MSTAR SOC    /    冻结 ResNet-18    /    以同一 DDIM 终点做干预    /    固定输入诊断",22,muted)
    table = read_rows(DEST/"intervene_val.csv")+read_rows(DEST/"intervene_witness.csv")
    box(40,150,1400,535,"white")
    label(72,190,"A    只改变引导幅度，两组输入呈相反趋势",26)
    for k,(route,title,color) in enumerate([("current","验证集固定 PGD-10",blue),("witness","已知模板反例",orange)]):
        values = {r["method"]:r for r in table if r["route"]==route}
        left = 150+650*k
        n = int(values["ddim"]["n"])
        label(left-42,241,title+f"   ·   {n} 张",21,color)
        for pct in (0,50,100):
            y = 459-1.6*pct
            line(left,y,left+510,y,"#dce4ec",1)
            label(left-29,y,str(pct)+"%",15,muted,"rm")
        last = None
        for i,name in enumerate(("ddim","quarter","half","three","continuous")):
            num = int(values[name]["correct"])
            x,y = left+i*124,459-160*num/n
            if last:
                line(last[0],last[1],x,y,color,3)
            box(x-6,y-6,x+6,y+6,color,6)
            label(x,y-20,str(num),18,color,"mm")
            label(x,486,str(i*.25).rstrip("0").rstrip("."),17,muted,"mm")
            last = (x,y)
        label(left+250,514,"改动比例",16,muted,"mm")
    box(40,561,1400,915,"white")
    label(72,606,"B    控制器保住了部分正确终点，也放弃了更多纠错机会",25)
    label(72,649,"SOC 固定 PGD-20    /    只看两路中恰有一路正确的样本    /    横条为组内判对比例",19,muted)
    rows = read_rows(DEST/"conditional.csv")
    for j,(b,d,title) in enumerate((("1","0","仅模板对"),("0","1","仅 DDIM 对"))):
        row, = [r for r in rows if r["stage"]=="soc" and r["route"]=="pgd" and r["bank"]==b and r["ddim"]==d]
        x = 83+655*j
        n = int(row["n"])
        label(x,700,f"{title}   ·   {n} 张",20)
        for i,(name,tag,color) in enumerate((("shrink","旧收缩",muted),("learned","首版",blue),("risk","补充训练",green))):
            y = 748+53*i
            hit = int(row[name])
            label(x,y,tag,19)
            box(x+112,y-10,x+475,y+10,"#e9edf0",5)
            box(x+112,y-10,x+112+363*hit/n,y+10,color,5)
            label(x+495,y,f"{hit} 张",20,color)
    label(49,951,"注    折线数字为正确张数。反例组按模板失败筛选，与验证集分母不同。图中不含整链白盒结果。",19,muted)
    canvas.resize((1440,1000),Image.Resampling.LANCZOS).save(DEST/"mechanism.png")


if __name__=="__main__":
    main()
