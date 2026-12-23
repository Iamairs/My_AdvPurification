"""E3/E5. Read edited pixels and matched classification controls on frozen data."""
import sys
import time
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np

from experiment import (atomic_json, dev_data, evaluation, file_hash, gpu_memory, json_hash, load,
                        paths, read, save, source, write_rows)
from data import valid
from v3_cache import DEST, OUT, cached, setup
from v3_common import build, gr, rows_for
from v3_learn import restore_heads, fuse
from v3_cohort import read_rows
from cross_vehicle import get_vv
from external_views import get_extra
from summarize_adaptive import matched
from advpur.research.diffpure.continuous_guidance import Continuous

READERS = ("raw","ddim","old_bank","bank","hard","calibrated","fusion",
           "constant","continuous","shrink","learned","ce","local")
IMAGES = ("ddim","shrink","learned","ce","local")


def dataset(spec,stage):
    if stage=="soc":
        d = evaluation(spec)
        return d, [("clean","raw","clean"),("pgd","raw_pgd","pgd"),("aa","raw_aa","aa")]
    if stage=="transfer":
        root = paths.BASE/"transfer"
        protocol = read(root/"protocol.json")
        if json_hash(spec)!=protocol["source"] or json_hash(protocol)!=read(paths.BASE/"transfer.json")["protocol"]:
            raise ValueError("Different source")
        data = defaultdict(list)
        for j in range(0,len(protocol["ids"]),10):
            path = root/f"{j:04d}.pt"
            if read(path.with_suffix(".json"))!=[json_hash(protocol),file_hash(path)]:
                raise ValueError("Changed chip")
            b = torch.load(path,weights_only=True,map_location="cpu")
            if list(b["ids"])!=protocol["ids"][j:j+10]:
                raise ValueError("Transfer mismatch")
            data["y"].append(b["labels"])
            for name in ("clean","res8_pgd","res8_autoattack","mob8_pgd","mob8_autoattack"):
                data["raw_"+name].append(b["views"][name]["x"])
                data[name].append(b["views"][name]["z"])
        d = {k:torch.cat(v) for k,v in data.items()}
        d.update(ids=protocol["ids"],raw=d["raw_clean"])
        return d, [(name,"raw_"+name,name) for name in ("clean","res8_pgd","res8_autoattack","mob8_pgd","mob8_autoattack")]
    if stage=="vv":
        d = get_vv(spec)[0]
    else:
        d = get_extra(spec,stage)[0]
        packs = [b for _,b in cached(spec,stage,d)]
        d.update(clean=torch.cat([b["z"][0,0] for b in packs]),
                 pgd=torch.cat([b["z"][0,1] for b in packs]),raw_pgd=torch.cat([b["adv"] for b in packs]))
    return d,[("clean","raw","clean"),("pgd","raw_pgd","pgd")]


def geometry(image,clean,z):
    # Fixed central 48x48 support, never adjusted to the query label or method.
    def center(v):
        return v[:,:,40:88,40:88].flatten(1)
    def peak(v):
        i = center(v).argmax(1)
        return torch.stack([i//48,i%48],1).float()
    err = (image-clean).square()
    delta = (image-z).square()
    core = center(err).sum(1)
    bg = (err.flatten(1).sum(1)-core).clamp_min(0)
    return dict(rmse=gr.rms(image-clean)*255,edit=gr.rms(image-z)*255,
                target=(core/2304).sqrt()*255,bg=(bg/(128**2-2304)).sqrt()*255,
                focus=center(delta).sum(1)/delta.flatten(1).sum(1).clamp_min(1e-14),
                peak=(peak(image)-peak(clean)).norm(dim=1))


@torch.no_grad()
def analyze(net,mobile,old,head,soft,x,z,y,clean):
    out = net.direction(x,z)
    features, logits, scores = net.observe(x,z,out)
    gain = head.gain(features)
    w = features[:,1]
    hard = torch.where(w>=.5,scores.argmax(1),logits.argmax(1))
    a = gr.blend(z,out,w)
    b = gr.blend(z,out,gain)
    control = {}
    for k in ("ce","local"):
        d = net.direction(x,z,k)-z
        control[k] = gr.match_energy(z,d,gr.rms(b-z))
    images = dict(ddim=z,shrink=a,learned=b,**control)
    pred = dict(label=y,weight=w,gain=gain,raw=net.base(x).argmax(1),old_bank=old.bank(x).argmax(1),
                bank=scores.argmax(1),hard=hard,calibrated=fuse(scores,logits,
                    w.new_full(w.shape,soft["gain"]),soft["temp"]).argmax(1),
                fusion=fuse(scores,logits,gain,.075).argmax(1),
                constant=net.base(old.edit(x,z)).argmax(1),continuous=net.base(out).argmax(1))
    gt = gr.unit(gr.encode(net.base,clean)[0][-1])
    for name,v in images.items():
        h,l = gr.encode(net.base,v)
        m = mobile(v)
        if not torch.isfinite(l).all() or not torch.isfinite(m).all() or v.min()<0 or v.max()>1:
            raise ValueError("Nonfinite image or reader")
        pred[name] = l.argmax(1)
        pred[name+"_mobile"] = m.argmax(1)
        pred[name+"_cos"] = (gt*gr.unit(h[-1])).sum(1)
        pred.update({name+"_"+k:value for k,value in geometry(v,clean,z).items()})
    return pred


def summarize(stage,rows,meta):
    totals,geom,groups,comparisons = [],[],[],[]
    for route in sorted(set(r["route"] for r in rows)):
        pack = [r for r in rows if r["route"]==route]
        col = lambda k:np.array([r[k] for r in pack])
        ok = {k:col(k)==col("label") for k in READERS}
        for name,hits in ok.items():
            totals.append(dict(stage=stage,route=route,method=name,n=len(hits),correct=int(hits.sum()),
                both_wrong_fixed=int((hits & ~ok["ddim"] & ~ok["bank"]).sum()),
                both_right_lost=int((~hits & ok["ddim"] & ok["bank"]).sum()),
                saved=int((hits & ~ok["raw"]).sum()),harmed=int((~hits & ok["raw"]).sum())))
        for k in ("ddim","bank","shrink","calibrated","hard","fusion","ce","local"):
            comparisons.append(dict(stage=stage,route=route,ref=k,**matched(ok["learned"],ok[k])))
        for name in IMAGES:
            geom.append(dict(stage=stage,route=route,method=name,n=len(pack),
                     mobile=int((col(name+"_mobile")==col("label")).sum()),
                     edit_p95=np.quantile(col(name+"_edit"),.95),
                     **{k:col(name+"_"+k).mean() for k in ("cos","edit","rmse","target","bg","focus","peak")}))
        if meta:
            bygroup = defaultdict(list)
            for i,r in enumerate(pack):
                item = meta[r["sample"]]
                if int(item["label"])!=r["label"]:
                    raise ValueError("Misaligned external metadata")
                for k in ("name","serial","depression"):
                    bygroup[k,item[k]].append(i)
            for (key,value),idx in bygroup.items():
                groups.append(dict(stage=stage,route=route,field=key,group=value,n=len(idx),
                                   **{k:int(v[idx].sum()) for k,v in ok.items()}))
    for name,table in (("totals",totals),("geometry",geom),("groups",groups),("pairs",comparisons)):
        if table:
            write_rows(DEST/f"{stage}_{name}.csv",table)


def run(device,stages):
    setup(device)
    spec = source()
    net,mobile,refs = build(spec,device)
    cfg,heads = restore_heads(device)
    head = heads[cfg["single"]]
    old = Continuous(refs.base,refs.bank,refs.centroids,mode="constant")
    for stage in stages:
        start = time.monotonic()
        d,views = dataset(spec,stage)
        info = dict(stage=stage,source=json_hash(spec),samples=json_hash(d["ids"]),device=device,
                    head=cfg["single"],weights=file_hash(OUT/"heads.pt"),code=file_hash(Path(__file__)))
        meta_path = {"soc":"soc_angles","vv":"vv_angles","cv":"external_chips","dep30":"external_chips"}.get(stage)
        meta = {r["sample"]:r for r in read_rows(paths.DOC/(meta_path+".csv"))} if meta_path else {}
        rows = []
        for route,x,z in views:
            path = OUT/"eval"/f"{stage}_{route}.pt"
            key = [json_hash(info),route]
            if not valid(path,key):
                pack = []
                for j in range(0,len(d["ids"]),32):
                    sl = slice(j,j+32)
                    inputs = [d[k][sl].to(device) for k in (x,z,"y","raw")]
                    pred = analyze(net,mobile,old,head,cfg["soft"],*inputs)
                    pack.extend(rows_for(d["ids"][sl],route,pred))
                save(path,pack,key)
            pack = load(path,key)
            if [r["sample"] for r in pack]!=d["ids"]:
                raise ValueError("Unpaired route")
            print(stage,route,{k:sum(r[k]==r["label"] for r in pack) for k in READERS},flush=True)
            rows.extend(pack)
        write_rows(DEST/f"{stage}_images.csv",rows)
        summarize(stage,rows,meta)
        atomic_json(DEST/f"{stage}_protocol.json",dict(**info,seconds=time.monotonic()-start,peak=gpu_memory(device)))


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2:])
