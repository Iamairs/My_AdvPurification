"""Generate reference mistakes strictly inside each training fold or validation split."""
from pathlib import Path
import torch

from experiment import dev_data, file_hash, init, json_hash, load, save, source, write_rows
from v3_cache import DEST, OUT
from v3_folds import folds, identity
from improve_bank import restore_selected, t
from template_verify import verify, check_data, box


def extract(data, ix, weights, name):
    x,y = data["raw"][ix],data["y"][ix]
    ids = [data["ids"][i] for i in ix]
    pixels = t.to_pixels(x,48)
    s,g,_ = t.integer_margins(pixels,y,weights,(8,))
    ref = [dict(sample=sid,label=int(y[i]),raw_clean=int(s[i].argmax()),margin8=int(g[8][i]))
           for i,sid in enumerate(ids)]
    result = verify(pixels.numpy(),y.numpy(),ids,weights.long().numpy(),ref,name,"fold")
    check_data(result,x,y,weights)
    idx = result["indices"]
    adv = x[idx].clone()
    adv[:,:,40:88,40:88] = result["points"].reshape(-1,1,48,48).float()/(255*box.MIX)
    if (t.TemplateClassifier(weights)(adv).argmax(1)==y[idx]).any():
        raise ValueError("Counterexample failed")
    return dict(ix=ix[idx],adv=adv)


def main():
    init("cpu",.1)
    spec = source()
    tr = dev_data(spec,"train")
    val = dev_data(spec,"val")
    banks, choice = restore_selected(spec)
    parts = {}
    for f,ix,test,_,_ in folds(tr):
        w = load(OUT/f"fold_{f}.pt",identity(spec,f,ix,test))["weights"]
        parts[str(f)] = extract(tr,test,w,"train"+str(f))
    parts["val"] = extract(val,torch.arange(len(val["ids"])),banks[choice],"val")
    rows = []
    for k,rec in parts.items():
        data = val if k=="val" else tr
        rows.extend(dict(fold=k,sample=data["ids"][i],label=int(data["y"][i])) for i in rec["ix"])
    if len(set(r["sample"] for r in rows))!=len(rows):
        raise ValueError("Overlapping folds")
    write_rows(DEST/"risk_inputs.csv",rows)
    save(OUT/"risk_inputs.pt",parts,[json_hash(spec),file_hash(DEST/"risk_inputs.csv")])
    print({k:len(v["ix"]) for k,v in parts.items()})


if __name__=="__main__":
    main()
