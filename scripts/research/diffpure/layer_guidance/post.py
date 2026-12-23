"""Full fixed evaluation of the DDIM-first regression suggested by the projection study."""
from collections import defaultdict

from pathlib import Path

import torch

from experiment import DOC, ROOT, paths, file_hash, evaluation, init, json_hash, load, read, restore, save, source, write_rows
from advpur.research.diffpure.layer_guidance import early, refine
from summarize_adaptive import matched
from data import valid


@torch.no_grad()
def main():
    init("cpu",.1)
    spec = source()
    refs = restore(spec,"cpu")
    data = evaluation(spec)
    ext = set(read(paths.BASE/"transfer/protocol.json")["ids"])
    groups = defaultdict(list)
    for route in ("clean","pgd","aa"):
        for j in range(0,len(data["ids"]),16):
            sl = slice(j,j+16)
            path = ROOT/"post"/route/f"{j:04d}.pt"
            key = [json_hash(spec),route,j,json_hash(read(ROOT/"robust.json")),file_hash(Path(__file__))]
            if not valid(path,key):
                z = data[route][sl]
                target = refs.heads["robust"](early(refs.base,z))
                edited = refine(refs.base,z,target,z.new_ones(len(z)))
                values = torch.stack([refs.base(z),refs.base.backbone.fc(target),refs.base(edited)])
                if not torch.isfinite(values).all():
                    raise ValueError("Non-finite score")
                save(path,dict(ids=data["ids"][sl],pred=values.argmax(2)),key)
            item = load(path,key)
            if item["ids"]!=data["ids"][sl]:
                raise ValueError("Order mismatch")
            for i,sid in enumerate(item["ids"]):
                groups[route].append(dict(sample=sid,route=route,label=int(data["y"][i+j]),
                        extension=int(sid in ext),ddim=int(item["pred"][0,i]),
                        readout=int(item["pred"][1,i]),guided=int(item["pred"][2,i])))
            if j%400==0:
                print(route,j,flush=True)
    stats = []
    for route,rows in groups.items():
        if [r["sample"] for r in rows]!=spec["ids"]["test"]:
            raise ValueError("Missing predicted rows")
        for cohort,subset in (("all",rows),("excluding_extension",[r for r in rows if not r["extension"]])):
            for method,baseline in (("readout","ddim"),("guided","ddim"),("guided","readout")):
                hit = [r[method]==r["label"] for r in subset]
                ref = [r[baseline]==r["label"] for r in subset]
                stats.append(dict(route=route,cohort=cohort,method=method,ref=baseline,
                                  correct=sum(hit),base=sum(ref),**matched(hit,ref)))
                print(route,cohort,method,baseline,sum(hit),sum(ref))
    write_rows(DOC/"post.csv",stats)
    write_rows(DOC/"post_predictions.csv",[r for rows in groups.values() for r in rows])


if __name__=="__main__":
    main()
