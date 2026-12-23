"""Can a label-free observation constraint repair shallow-to-deep regression?"""
from collections import defaultdict

import torch

from experiment import DOC, file_hash, init, json_hash, paths, read, restore, source, write_rows
from advpur.research.diffpure.layer_guidance import early, encode, refine, unit
from summarize_adaptive import matched


def project(x, z, budget=8/255):
    # For in-budget inputs the box contains the clean image. No labels enter here.
    return x+(z-x).clamp(-budget,budget)


@torch.no_grad()
def main():
    init("cpu",.1)
    spec = source()
    refs = restore(spec,"cpu")
    root = paths.BASE/"transfer"
    protocol = read(root/"protocol.json")
    if json_hash(spec)!=protocol["source"] or json_hash(protocol)!=read(paths.BASE/"transfer.json")["protocol"]:
        raise ValueError("Incompatible cohort")
    records = defaultdict(list)
    for j in range(0,200,10):
        path = root/f"{j:04d}.pt"
        if read(path.with_suffix(".json")) != [json_hash(protocol),file_hash(path)]:
            raise ValueError("Changed inputs")
        b = torch.load(path,weights_only=True,map_location="cpu")
        if list(b["ids"])!=protocol["ids"][j:j+10]:
            raise ValueError("Invalid IDs")
        clean = b["views"]["clean"]["x"]
        h0 = early(refs.base,clean)
        target = encode(refs.base,clean)[0][-1]
        for route in ("clean","res8_pgd","res8_autoattack"):
            x,z = (b["views"][route][k] for k in ("x","z"))
            y = b["labels"]
            box = project(x,z)
            if ((box-clean).abs()>(z-clean).abs()+1e-6).any() or (x-clean).abs().max()>8/255+2e-6:
                raise ValueError("Inconsistent clean reference or budget")
            baseline = refs.base(z).argmax(1)
            for view, img in (("raw",x),("diffused",z),("projected",box)):
                feat = early(refs.base,img)
                shallow = (unit(feat)*unit(h0)).sum(1)
                input_pred = refs.base(img).argmax(1)
                for head in ("lr","robust"):
                    deep = refs.heads[head](feat)
                    cos = (unit(deep)*unit(target)).sum(1)
                    pred = refs.base.backbone.fc(deep).argmax(1)
                    guided = refine(refs.base,z,deep,x.new_ones(len(x)))
                    logits = refs.base(guided)
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite logits")
                    final = logits.argmax(1)
                    for i,sid in enumerate(b["ids"]):
                        records[route,head,view].append(dict(sample=sid,route=route,head=head,view=view,
                            label=int(y[i]),ddim=int(baseline[i]),input_pred=int(input_pred[i]),
                            proxy=int(pred[i]),guided=int(final[i]),shallow=float(shallow[i]),deep=float(cos[i])))
        if j%50==0:
            print(j+10,flush=True)
    summary = []
    for (route,head,view),rows in records.items():
        if [r["sample"] for r in rows]!=protocol["ids"]:
            raise ValueError("Incomplete cohort")
        hit = {k:[r[k]==r["label"] for r in rows] for k in ("ddim","input_pred","proxy","guided")}
        summary.append(dict(route=route,head=head,view=view,
                       **{k:sum(v) for k,v in hit.items()},
                       **{k:round(sum(r[k] for r in rows)/len(rows),6) for k in ("shallow","deep")},
                       **matched(hit["guided"],hit["ddim"])))
        print(route,head,view,sum(hit["proxy"]),sum(hit["guided"]))
    write_rows(DOC/"projection.csv",summary)
    write_rows(DOC/"projection_predictions.csv",[r for group in records.values() for r in group])


if __name__=="__main__":
    main()
