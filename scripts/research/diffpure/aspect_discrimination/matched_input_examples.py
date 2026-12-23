"""Display one real pair per nonempty fixed-vs-direct outcome group."""
from __future__ import annotations

from pathlib import Path

from paths import DOC,init,json_hash
from data import load,write_rows
from verify_archive import unique,read,json_data
from matched_inputs import EXAMPLES,NEAR
from image_examples import chip
from study_figures import Figure,TEAL,ORANGE,INK,SUB,PALE,DIM


def select(table):
    groups = {}
    for key,sid in table:
        if key!="pgd":
            continue
        a,b = table[key,sid],table[NEAR,sid]
        if a["label"]!=b["label"] or a["cohort"]!=b["cohort"]:
            raise ValueError("Unmatched cases")
        pair = (a[NEAR]==a["label"],b[NEAR]==b["label"])
        groups.setdefault(pair,[]).append(sid)
    if sum(map(len,groups.values()))!=200:
        raise ValueError("Expected the two nonoverlapping cohorts")
    for pair in ((True,False),(True,True),(False,False),(False,True)):
        if pair in groups:
            choices = sorted(groups[pair])
            yield pair,len(choices),choices[len(choices)//2]


def main():
    init("cpu",.1)
    protocol = json_data("matched_inputs_protocol")
    labels = protocol["classes"]
    images = load(EXAMPLES,[json_hash(protocol)])
    table = unique(read("matched_inputs_images"),("input","sample"))
    groups = list(select(table))
    fig = Figure("08    同输入判别     /     近方位图像校正 · 原 ResNet-18 · 200 张",
                 "同一张图，为什么换了攻击对象就会换答案？",
                 "固定 PGD 针对原分类器，整链 PGD 针对含近方位校正的完整防御。两行使用相同的扩散噪声。",
                 h=456+len(groups)*486,w=2000)
    headers = ("原图","受扰输入","输入扰动","DDIM 终点","校正后","校正残差")
    xx = [164+229*j for j in range(len(headers))]
    for x,header in zip(xx,headers):
        fig.text(x,268,header,26,INK,True,"mm")
    fig.text(1506,268,"预测",26,INK,True,"mm")
    fig.text(1789,268,"真类间隔",26,INK,True,"mm")
    displayed = []
    for i,(pair,count,sid) in enumerate(groups):
        y = 312+i*486
        example = images[sid]
        label = int(table["pgd",sid]["label"])
        if i%2==0:
            fig.draw.rectangle((26,y-11,1974,y+452),fill=PALE)
        fig.im.paste(chip(example["clean"]),(xx[0]-103,y+8))
        fig.text(xx[0],y+255,"真值  "+labels[label],25,TEAL,True,"mm")
        fig.text(xx[0],y+302,Path(sid).stem,23,SUB,False,"mm")
        fig.text(xx[0],y+352," → ".join("对" if v else "错" for v in pair),27,INK,True,"mm")
        fig.text(xx[0],y+399,f"组内 {count} 张",23,SUB,False,"mm")
        for j,key in enumerate(("pgd",NEAR)):
            top = y+228*j
            r = table[key,sid]
            x,z,u = (example[key][q] for q in ("x","endpoint","edited"))
            delta,edit = x-example["clean"],u-z
            if max(float(v.abs().max()) for v in (delta,edit))>8/255+2e-6:
                raise ValueError("Displayed edit out of bounds")
            for idx,v in enumerate((x,delta,z,u,edit),start=1):
                fig.im.paste(chip(v,idx in (2,5)),(xx[idx]-103,top))
            fig.text(1450,top+26,("固定 PGD","整链 PGD")[j],27,INK,True)
            for q,method in enumerate(("ddim",NEAR)):
                v = int(r[method])
                color = TEAL if v==label else ORANGE
                yy = top+87+q*54
                fig.text(1450,yy,("校正前","校正后")[q],23,SUB)
                fig.text(1560,yy,labels[v],24,color,True)
                fig.text(1790,yy,f"{float(r[method+'_gap']):+.2f}",25,color,True,"mm")
            fig.text(1450,top+191,f"校正量 RMS   {float(r[NEAR+'_rms']):.2f} 灰度级",22,SUB)
            displayed.append(dict(sample=sid,group_n=count,fixed_hit=int(pair[0]),direct_hit=int(pair[1]),
                                  route=key,label=label,ddim=r["ddim"],near=r[NEAR],gap_before=r["ddim_gap"],
                                  gap_after=r[NEAR+"_gap"],mean_edit_rms=r[NEAR+"_rms"]))
        if i+1<len(groups):
            fig.line(52,y+462,1948,y+462,DIM,1)
    fig.footer("红色表示变亮，蓝色表示变暗。两列差分都用 ±8 灰度级。间隔为真类分数减最高异类分数，正值表示判对。",
               "图像取第一个噪声，预测和间隔用五次平均分数，校正量为五次 RMS 均值。按校正后两路正误分组，取每组文件路径排序居中的样本。")
    fig.save("matched_input_examples")
    write_rows(DOC/"matched_input_examples.csv",displayed)


if __name__=="__main__":
    main()
