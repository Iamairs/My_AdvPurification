"""局部统计的配对干预。涉及原片的交换只用于开发诊断，不作为推理或白盒鲁棒性评估。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import adaptive, consensus, moment_restore as m
from advpur.research.local_reliability import protocol as p, sampler as s, texture_direction as d
from scripts.research.local_reliability import report, strength
from scripts.research.local_reliability.adaptive import probe, contrast

GROUPS = ("pgd", "vit_pgd", "pgd4", "vit4")


def magnitude(u):
    return u.square().flatten(1).mean(1).sqrt()


def matched(base, alternatives):
    """凸组合缩到同一原片上最小的实际改动 RMS，比较最终裁剪后的幅度。"""
    radii = {k: magnitude(x-base) for k,x in alternatives.items()}
    radius = torch.stack(list(radii.values())).amin(0)
    return {k:torch.lerp(base, x, (radius/radii[k].clamp_min(1.e-12))[:, None, None, None])
            for k,x in alternatives.items()}


def intervention(x, y, pos, neg):
    """固定一个纹理方向，分别更换窗口均值或方差。x 只在明确标出的诊断支路中使用。"""
    v = m.measure(pos, neg)
    predicted = (v.mu,v.var+v.lost)
    original = m.moments(x, 5)
    observed = m.moments(y, 5)
    mu, sd2 = observed
    images, anchors = {}, {}

    def add_block(name, ref, statistics):
        u, var = statistics
        base = d.project(ref, u, var)
        options = dict(mean=d.project(ref, mu, var), sd=d.project(ref, u, sd2),
                       shift=d.project(ref, u+s.shifted(mu-u), var))
        if name == "original":
            options["detail"] = d.project(y, u, var)
        scaled = matched(base, options)
        combined = dict(base=base, both=d.project(ref,mu,sd2), **options,
                        **{"equal_"+k:q for k,q in scaled.items()})
        for key,img in combined.items():
            images[name+"_"+key] = img
            anchors[name+"_"+key] = base

    add_block("diffusion", v.center, predicted)
    add_block("oracle", v.center, original)
    add_block("original", x, original)
    # 由原图或受扰图取均值、标准差和方向三个因素。原方向一半已在 original 中。
    for key, mean, variance in [("mean",mu,original[1]), ("sd",original[0],sd2), ("both",mu,sd2)]:
        images["observed_"+key] = d.project(y, mean, variance)
        anchors["observed_"+key] = images["original_base"]
    return images, anchors


@torch.no_grad()
def main():
    tab = report.Table("test")
    dev = p.base.device()
    cfg = p.base.configuration()
    readers = p.ev.networks(cfg, p.base.development(cfg), dev)
    chain = s.Purifier(*p.base.audited(cfg, probe.PRIOR, dev)).eval()
    inputs, archive = contrast.sources(tab, cfg, 40)
    parent = p.base.read_json(probe.DOC/"contrast/protocol.json")
    if (parent["archives"] != archive or parent["previous"] != json_hash(tab.meta)
            or any(p.dc.digest([v]) != parent["inputs"][k] for k, v in inputs.items())):
        raise ValueError("开发原片改变")
    rows, summary = [], []
    batch = tab.meta["batch"]
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != tab.meta["arithmetic"]:
            raise ValueError("数值策略改变")
        for group in GROUPS:
            data = inputs[group]
            for j,i in enumerate(range(0,len(data),batch)):
                y, x = [item[i:i+batch].to(dev) for item in (data,inputs["clean"])]
                torch.cuda.manual_seed(tab.seed+j)
                z = torch.randn_like(y)
                pos, neg = consensus.paired_outputs(chain, y, z, level=120)
                if group in ("pgd","vit_pgd"):
                    prior = strength.record(tab,"wide120",group)["output"]
                    torch.testing.assert_close(pos.cpu(), prior[i:i+batch], rtol=0, atol=0)
                images, anchors = intervention(x, y, pos, neg)
                for block in ("diffusion","oracle","original"):
                    values = torch.stack([magnitude(im-anchors[key])*255 for key, im in images.items()
                                          if key.startswith(block+"_equal_")])
                    if float((values.amax(0)-values.amin(0)).max()) > 1.e-5:
                        raise ValueError("实际幅度匹配失败")
                for name, image in images.items():
                    stats = {k:v.cpu() for k,v in p.ev.stats(image,x,y,readers).items()}
                    rms = (magnitude(image-anchors[name])*255).cpu()
                    for h in range(len(y)):
                        rows.append(dict(group=group, method=name, index=i+h, label=int(tab.labels[i+h]),
                                         predictions="|".join(str(int(stats[k][h])) for k in report.READERS),
                                         relative_rms=float(rms[h]), **{k:float(stats[k][h]) for k in report.QUALITY}))
            for name in images:
                part = [r for r in rows if r["group"] == group and r["method"] == name]
                summary.append(dict(group=group, method=name, n=len(part),
                            **{k:sum(int(r["predictions"].split("|")[h]) == r["label"] for r in part)
                               for h,k in enumerate(report.READERS)},
                            **{k:sum(r[k] for r in part)/len(part) for k in ("relative_rms",*report.QUALITY)}))
            print(group,len(images),"methods",len(rows),"rows",flush=True)
    folder = probe.DOC/"intervention"
    report.save(folder/"per_image.csv",rows)
    report.save(folder/"summary.csv",summary)
    atomic_json(folder/"protocol.json", dict(contrast=json_hash(parent), groups=list(GROUPS),
                spec=dict(level=120, window=5, probe=1, use="post-holdout, prior 40 development IDs only",
                          oracle="oracle, original and observed require paired clean information"),
                readers=list(report.READERS), seed=tab.seed, exploratory=True,
                code=p.dc.code_hashes(__file__,consensus.__file__,adaptive.__file__,s.__file__,d.__file__,m.__file__)))


if __name__ == "__main__":
    main()
