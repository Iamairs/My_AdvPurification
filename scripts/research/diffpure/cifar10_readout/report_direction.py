"""Rebuild tables from compressed per-chip scores. Use only NumPy and the standard library."""
from pathlib import Path
import csv
import gzip
import hashlib
import io
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT/"docs/research/diffpure/cifar10_readout/direction"


def load(split):
    meta = json.loads((OUT/("protocol.json" if split=="paired" else "extra_protocol.json")).read_text(encoding="utf8"))
    payload = (OUT/(split+".json.gz")).read_bytes()
    if hashlib.sha256(payload).hexdigest()!=meta["paired"]:
        raise ValueError("Per-chip file changed")
    return meta,json.loads(gzip.decompress(payload))


def write(stem, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    target = OUT/(stem+".csv")
    if "--check" in sys.argv:
        if target.read_text(encoding="utf8")!=stream.getvalue():
            raise ValueError("Table mismatch: "+stem)
    else:
        target.write_text(stream.getvalue(),encoding="utf8",newline="")


def hit(item):
    assert len(item["pred"])==200
    return np.array([int(v)==i%10 for i,v in enumerate(item["pred"])])


def interval(weights, y, valid):
    # Original chips are the units. A draw carries every noise replicate and attack together.
    counts = np.einsum("ij,j->i",weights,valid.sum(0))
    total = np.einsum("ij,j->i",weights,(y*valid).sum(0))
    return [round(q,6) for q in np.quantile(total/counts,[.025,.975])]


def decisions(tag, rows, clean, method, weights):
    now, base, prev = [np.stack([hit(r[k]) for r in rows]) for k in (method,"raw","final")]
    untouched = np.stack([hit(c["raw"]) for c in clean])
    clean_now = np.stack([hit(c[method]) for c in clean])
    eligible = np.tile(untouched,(len(rows)//len(clean),1))&~base
    diff = 100*(now.astype(float)-prev)
    ci = interval(weights,diff,np.ones_like(now))
    item = dict(**tag,method=method,n=now.size,correct=int(now.sum()),accuracy=round(100*now.mean(),5),
                delta_pp=round(diff.mean(),5),lo=ci[0],hi=ci[1],gained=int((now&~prev).sum()),
                lost=int((prev&~now).sum()),eligible=int(eligible.sum()),recovered=int((eligible&now).sum()),
                clean_n=clean_now.size,clean=int(clean_now.sum()),spoiled=int((untouched&~clean_now).sum()),
                rmse="",ssim="",edge_cos="",better="",joint="",better_final="",short="",long="",never="")
    if method=="final":
        symbols = "".join(r["final"]["ray"] for r in rows)
        item.update(short=symbols.count("s"),long=symbols.count("l"),never=symbols.count("x"))
        assert item["short"]+item["long"]+item["never"]==item["eligible"]-item["recovered"]
    if "rmse" in rows[0][method]:
        def data(m,metric):
            return np.stack([r[m][metric] for r in rows])
        for metric in ("rmse","ssim","edge_cos"):
            item[metric] = round(data(method,metric).mean(),6)
        better = data(method,"rmse")<data("raw","rmse")
        item.update(better=int(better.sum()),joint=int((eligible&now&better).sum()),
                    better_final=int((data(method,"rmse")<data("final","rmse")).sum()))
    return item


def summarize():
    main, a = load("paired")
    hold, b = load("extra")
    assert len(set(main["views"]["ids"]+hold["ids"]))==400
    assert main["views"]["reader"]==hold["reader"]
    assert main["views"]["models"]["mirror"]["sha256"]==hold["model"]
    rng = np.random.default_rng(20270101)
    weights = rng.multinomial(20,[.05]*20,size=(5000,10)).transpose(0,2,1).reshape(5000,200)
    tables,angles = [],[]
    for split, records in (("main",a),("extra",b)):
        for cfg in dict.fromkeys(k.rsplit("_",1)[0] for k in records):
            draws = [v for k,v in records.items() if k.startswith(cfg+"_")]
            clean = [v["decisions"]["clean"] for v in draws]
            routes = [k for k in draws[0]["decisions"] if k!="clean"]
            for attack in ["all",*routes]:
                keys = routes if attack=="all" else [attack]
                tag = dict(split=split,model=cfg,attack=attack)
                rows = [z["decisions"][k] for k in keys for z in draws]
                for method in clean[0]:
                    tables.append(decisions(tag,rows,clean,method,weights))
                scored = [z["geometry"][k] for k in keys for z in draws]
                for field in scored[0]:
                    method,space = field.split("/")
                    valid,cos,closer,donor = (np.stack([s[field][k] for s in scored])
                                             for k in ("valid","cosine","closer","donor"))
                    lo,hi = interval(weights,cos,valid)
                    gap = interval(weights,cos-donor,valid)
                    angles.append(dict(**tag,method=method,space=space,n=int(valid.sum()),
                                       cos=round(cos[valid].mean(),6),lo=lo,hi=hi,
                                       donor=round(donor[valid].mean(),6),gap_lo=gap[0],gap_hi=gap[1],
                                       positive=int((cos[valid]>0).sum()),closer=int(closer[valid].sum())))
    write("accuracy",tables)
    write("angles",angles)
    print("Checked",len(tables),"decision and",len(angles),"geometry rows, 400 distinct test IDs")


if __name__=="__main__":
    summarize()
