"""Pair all routes by original ID. Bootstrap chips, never the repeated decisions."""
from pathlib import Path
import sys

import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.config import resolve_path
from advpur.common.artifacts import atomic_json, file_hash
from advpur.research.diffpure.mstar_linear import resources
from advpur.research.diffpure.mstar_linear.cross_attack import protocol as p
from advpur.research.diffpure.mstar_linear.layer_recovery import capture as c

DEST = c.ROOT/"direction"
R = p.READERS
SPACES = ("pixel","L1","L2","L3","L4","source","other")


def mean(v):
    return round(float(v.mean()), 7) if len(v) else ""


def join(records, keys, stage, path, space):
    result = []
    for key in keys:
        source = key.split("/")[0]
        r = records[key][stage][path]
        names = [source] if space=="source" else [space]
        if space=="other":
            names = [name for name in R if name!=source]
        result.extend([r[name] for name in names])
    return {k:np.stack([s[k].numpy() for s in result]) for k in result[0]} if path!="repeat" else np.stack(
        [s.numpy() for s in result])


def interval(weights, values, mask):
    total = np.einsum("ij,j->i",weights,(values*mask).sum(0))
    n = np.einsum("ij,j->i",weights,mask.sum(0))
    return tuple(round(float(x),6) for x in np.quantile(total/n,[.025,.975]))


def geometry(rows, records, keys, group, stage, space, path, weights):
    data = join(records, keys, stage, path, space)
    valid = data["valid"]
    if space=="other":
        nz = np.repeat(join(records,keys,stage,"maps","pixel")["length"]>0,3,0)
    else:
        nz = join(records,keys,stage,"maps","pixel")["length"]>0
    valid = valid & nz
    v = data["cos"]
    row = dict(group=group, stage=stage, space=space, total=v.size, n=int(valid.sum()),
               positive=int((v[valid]>0).sum()), closer=int(data["closer"][valid].sum()),
               cosine=mean(v[valid]), median=round(float(np.median(v[valid])),7))
    if path=="maps":
        for k in ("donor","swap","radial","partial","oracle","best","drift","length","move","end"):
            row[k] = mean(data[k][valid])
        row["repeat"] = mean(join(records,keys,"repeat","repeat",space)[valid]) if stage=="ddim01" else ""
        row["only_positive"] = int(((v>0)&~data["closer"]&valid).sum())
        row["gain_lo"],row["gain_hi"] = interval(weights,v-data["donor"],valid) if len(keys)>1 else ("","")
    row["lo"],row["hi"] = interval(weights,v,valid) if len(keys)>1 else ("","")
    rows.append(row)


def readout(records, keys, group, stage, clean):
    ix = np.arange(200)%10
    correct = {k:v.numpy()==ix[:,None] for k,v in clean.items()}
    data = []
    for key in keys:
        r = records[key]
        pos = R.index(key.split("/")[0])
        raw, pred = [r[t]["pred"].numpy()==ix[:,None] for t in ("raw",stage)]
        need = correct["raw"] & ~raw
        now = pred[:,pos]
        q = r[stage]["quality"]
        base = r["raw"]["quality"]
        good = (q["rmse"]<base["rmse"]).numpy()
        strict = good.copy()
        for k in ("ssim","bright_iou","edge_cos"):
            strict &= (q[k]>base[k]).numpy()
        off = np.arange(4)!=pos
        data.append(dict(n=200, clean=correct[stage][:,pos].sum(),
                         spoiled=(correct["raw"][:,pos]&~correct[stage][:,pos]).sum(),
                         correct=now.sum(), eligible=need[:,pos].sum(), recovered=(now&need[:,pos]).sum(),
                         better=good.sum(), joint=(good&now&need[:,pos]).sum(), strict=strict.sum(),
                         joint4=(strict&now&need[:,pos]).sum(), other_n=need[:,off].sum(),
                         other_recovered=(need[:,off]&pred[:,off]).sum(),
                         fail_both=(need[:,off]&need[:,pos,None]).sum(),
                         recover_both=(need[:,off]&need[:,pos,None]&now[:,None]&pred[:,off]).sum()))
    metrics = {k:mean(np.concatenate([records[key][stage]["quality"][k].numpy() for key in keys]))
               for k in ("rmse","ssim","bright_iou","edge_cos")}
    return dict(group=group, stage=stage, **{k:int(sum(row[k] for row in data)) for k in data[0]}, **metrics)


def main():
    torch.set_num_threads(2)
    root = resolve_path(resources.configuration()["linear_retraining"]["output"])/"direction_v1"
    info = resources.read_json(root/"done.json")
    ident = info["identity"]
    protocol = resources.read_json(p.TABLES/"protocol.json")
    if ident["order"]!=list(R) or ident["views"]["protocol"]!=file_hash(p.TABLES/"protocol.json"):
        raise ValueError("Unexpected protocol")
    clean = p.cached(root/"clean.pt", ident)
    records = {k:p.cached(root/(k.replace("/","_")+".pt"),dict(ident,key=k)) for k in protocol["groups"]}
    rng = np.random.default_rng(20270101)
    # Each ID occurs in the same position in every attack/source condition.
    weights = rng.multinomial(20, np.ones(20)/20, size=(3000,10)).transpose(0,2,1).reshape(3000,200).astype(float)
    groups = {a:[k for k in records if k.endswith("/"+a)] for a in p.ATTACKS}
    groups["linf"] = [k for k in records if k.endswith("_8_255")]
    groups["l2"] = [k for k in records if not k.endswith("_8_255")]
    groups.update({k:[k] for k in records})
    rows, local, images = [], [], []
    for group, keys in groups.items():
        for stage in clean:
            images.append(readout(records, keys, group, stage, clean))
            if stage=="raw":
                continue
            for space in SPACES:
                geometry(rows, records, keys, group, stage, space, "maps", weights)
                if stage in ("ddim05","ddim10","ddim15","ddim20"):
                    geometry(local, records, keys, group, stage, space, "local", weights)
    for name, table in [("vectors",rows),("increments",local),("images",images)]:
        p.SAVE(DEST/(name+".csv"),table)
    atomic_json(DEST/"run.json", dict(**info, summary=file_hash(__file__), bootstrap=3000, seed=20270101))
    print("Saved", len(rows),len(local),len(images))


if __name__=="__main__":
    main()
