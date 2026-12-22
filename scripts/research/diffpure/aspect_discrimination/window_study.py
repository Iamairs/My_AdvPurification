"""Tighten the 5x5 position search bounds with shared-pixel box verification."""
from __future__ import annotations
from collections import Counter
import math
from pathlib import Path
import time

import numpy as np
import torch

from paths import DOC,OUT,atomic_json,file_hash,init,json_hash,read,source,write_once
from data import load,save,since,valid,write_rows
from report import contrast
from compare_templates import cases,load_bank,STAGES
from margin_train import trained
from template_bank import SIZE
from advpur.research.diffpure.aspect_discrimination import box_verify,offsets,templates as t,window_verify as wv

DEST = OUT/"window_box"
BANKS = ("angle","pixels_kpp","texture_balanced")
MODES = ("initial","nominal","worst")
POSITION = 2


def evaluate(data,weights,expanded,tag,path):
    bank,labels,dist = expanded
    pixels = t.to_pixels(data["raw"],SIZE+2*POSITION)
    net = offsets.WindowClassifier(weights,POSITION)
    matrix = torch.from_numpy(bank).double()
    bound = math.ceil(t.GUARD*255*t.SCALE)
    scores = []
    for x in pixels.split(128):
        scores.append((x.double() @ matrix.T).long().numpy())
    scores = np.concatenate(scores)
    rows = []
    for i,(x,y,s) in enumerate(zip(pixels.numpy(),data["y"].tolist(),scores)):
        if i%512==0:
            # Test the entire kernel embedding, including off-center locations.
            single = torch.from_numpy(x).view(1,1,SIZE+2*POSITION,SIZE+2*POSITION)
            expected = np.array([s[labels==j].max() for j in range(10)])/(255*t.SCALE)
            np.testing.assert_allclose(net(single.double()/255).numpy()[0],expected,rtol=0,atol=1e-9)
            np.testing.assert_array_equal(s,np.einsum("ij,j->i",bank,x,dtype=np.int64,optimize=False))
        status,challenged,lp,active = wv.verify(x,y,s,bank,labels,dist,8,bound)
        rows.append(dict(sample=data["ids"][i],label=y,status=status,
                         challenged=challenged,iterations=lp,active=active))
    save(path,dict(rows=rows),tag)


def run():
    init("cpu",.1)
    torch.set_num_threads(5)
    spec = source()
    meta = dict(appearance=json_hash(read(DOC/"appearance_run.json")),position=POSITION,
                margin=json_hash(read(DOC/"margin_protocol.json")),source=json_hash(spec),
                methods=list(BANKS),modes=list(MODES),epsilon=8,guard=t.GUARD,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(wv.__file__),Path(offsets.__file__),
                                                   Path(t.__file__),Path(box_verify.__file__))})
    write_once(DEST/"protocol.json",meta)
    datasets = {}
    for stage in STAGES:
        d,groups = cases(spec,stage)
        datasets[stage] = ({k:d[k] for k in ("ids","raw","y")},groups)
        del d
    summary,paired,images = [],[],[]
    start = time.monotonic()
    statuses = {k:{} for k in STAGES}
    for mode in MODES:
        for bank in BANKS:
            name = f"{bank}_{mode}"
            weights = load_bank(spec,bank) if mode=="initial" else trained(spec,bank,0 if mode=="nominal" else 8)
            expanded = None
            for stage,(data,groups) in datasets.items():
                path = DEST/stage/(name+".pt")
                tag = [json_hash(meta),name,stage,json_hash(data["ids"])]
                if not valid(path,tag):
                    if expanded is None:
                        expanded = wv.expand(weights,POSITION)
                    evaluate(data,weights,expanded,tag,path)
                record = load(path,tag)["rows"]
                if data["ids"]!=[r["sample"] for r in record]:
                    raise ValueError("Unmatched evaluation data")
                v = np.array([r["status"] for r in record])
                statuses[stage][name] = v
                for sub,m in groups:
                    counts = Counter(v[m].tolist())
                    n = int(m.sum())
                    summary.append(dict(stage=stage,method=bank,training=mode,subset=sub,n=n,
                                        clean=round(100*(1-counts["clean_error"]/n),4),
                                        robust=counts["robust"],counterexample=counts["error"],
                                        open=counts["open"],clean_error=counts["clean_error"],
                                        lower=round(100*counts["robust"]/n,4),
                                        upper=round(100*(counts["robust"]+counts["open"])/n,4)))
                print(stage,name,dict(Counter(v.tolist())),since(start),flush=True)
            del expanded
    symbols = dict(robust="R",clean_error="C",error="E",open="?")
    for stage,(data,groups) in datasets.items():
        table = statuses[stage]
        for j,sid in enumerate(data["ids"]):
            images.append(dict(stage=stage,sample=sid,label=int(data["y"][j]),
                               **{name:symbols[v[j]] for name,v in table.items()}))
        for mode in MODES:
            for bank in BANKS[1:]:
                for sub,m in groups:
                    a,b = "angle_"+mode,bank+"_"+mode
                    paired.append(dict(stage=stage,method=a,ref=b,subset=sub,
                                       **contrast(table[a][m]=="robust",table[b][m]=="robust")))
    write_rows(DOC/"window_box.csv",summary)
    write_rows(DOC/"window_paired.csv",paired)
    write_rows(DOC/"window_status.csv",images)
    atomic_json(DOC/"window_protocol.json",meta)


if __name__=="__main__":
    run()
