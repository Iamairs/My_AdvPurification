"""Paired replay of the second controller, including all external scenarios."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiment import atomic_json, file_hash, gpu_memory, json_hash, paths, read, source, write_rows
from v3_cache import DEST, setup
from v3_common import build, gr, rows_for
from v3_evaluate import dataset, geometry
from v3_learn import fuse
from v3_cohort import read_rows
from v3_risk import restore_risk
from summarize_adaptive import matched


@torch.no_grad()
def main(device):
    setup(device)
    spec = source()
    net,mobile,_ = build(spec,device)
    head = restore_risk(device)
    start = time.monotonic()
    summary,details,groups = [],[],[]
    for stage in ("soc","transfer","vv","dep30","cv"):
        d,views = dataset(spec,stage)
        original = {(r["sample"],r["route"]):r for r in read_rows(DEST/f"{stage}_images.csv")}
        meta_name = {"soc":"soc_angles","vv":"vv_angles","cv":"external_chips","dep30":"external_chips"}.get(stage)
        meta = {r["sample"]:r for r in read_rows(paths.DOC/(meta_name+".csv"))} if meta_name else {}
        for route,xkey,zkey in views:
            rows = []
            for j in range(0,len(d["ids"]),32):
                sl = slice(j,j+32)
                x,z,y,clean = [d[k][sl].to(device) for k in (xkey,zkey,"y","raw")]
                out = net.direction(x,z)
                v,logits,scores = net.observe(x,z,out)
                gain = head.gain(v)
                edited = gr.blend(z,out,gain)
                h,l = gr.encode(net.base,edited)
                cosine = (gr.unit(h[-1])*gr.unit(gr.encode(net.base,clean)[0][-1])).sum(1)
                fields = dict(label=y,gain=gain,cos=cosine,risk=l.argmax(1),
                              mobile=mobile(edited).argmax(1),fusion2=fuse(scores,logits,gain,.075).argmax(1),
                              **geometry(edited,clean,z))
                fields.update(ddim=logits.argmax(1),bank=scores.argmax(1))
                pack = rows_for(d["ids"][sl],route,fields)
                for r in pack:
                    r.update(stage=stage)
                    old = original[r["sample"],route]
                    if any(int(old[k])!=r[k] for k in ("label","ddim","bank")):
                        raise ValueError("Changed baseline")
                    for k in ("learned","shrink","raw","hard","fusion","continuous"):
                        r[k] = int(old[k])
                rows.extend(pack)
            details.extend(rows)
            names = ("risk","fusion2","learned","shrink","raw","hard","fusion","continuous","ddim","bank","mobile")
            hits = {k:np.array([r[k]==r["label"] for r in rows]) for k in names}
            for ref in names[1:-1]:
                summary.append(dict(stage=stage,route=route,ref=ref,correct=int(hits["risk"].sum()),
                         baseline=int(hits[ref].sum()),mobile=int(hits["mobile"].sum()),
                         **{k:np.mean([r[k] for r in rows]) for k in ("cos","edit","rmse","target","bg","focus","peak")},
                         **matched(hits["risk"],hits[ref])))
            if meta:
                for k in ("name","serial","depression"):
                    values = [meta[r["sample"]][k] for r in rows]
                    for tag in sorted(set(values)):
                        ix = np.array(values)==tag
                        groups.append(dict(stage=stage,route=route,field=k,group=tag,n=int(ix.sum()),
                                           **{m:int(hits[m][ix].sum()) for m in names}))
            print(stage,route,{k:int(hits[k].sum()) for k in names[:4]},flush=True)
        write_rows(DEST/"risk_images.csv",details)
        write_rows(DEST/"risk_pairs.csv",summary)
        write_rows(DEST/"risk_groups.csv",groups)
    atomic_json(DEST/"risk_evaluation.json",dict(source=json_hash(spec),head=file_hash(DEST/"risk_head.json"),
            seconds=time.monotonic()-start,device=device,peak=gpu_memory(device),code=file_hash(Path(__file__))))


if __name__=="__main__":
    main(sys.argv[1])
