"""Retain the same image and compare the guiding classifier with an external reader."""
from collections import defaultdict

import torch

from experiment import (DOC, file_hash, init, json_hash, paths, read, restore, source, write_rows)
from advpur.research.diffpure.layer_guidance import refine
from audit_transport_geometry import mobile_classifier
from summarize_adaptive import matched
from report_transport_full import table


@torch.no_grad()
def main():
    init("cpu", .1)
    spec = source()
    refs = restore(spec,"cpu")
    root = paths.BASE/"transfer"
    protocol = read(root/"protocol.json")
    if json_hash(spec)!=protocol["source"] or json_hash(protocol)!=read(paths.BASE/"transfer.json")["protocol"]:
        raise ValueError("Incompatible cohort")
    mobile = mobile_classifier(paths.MOBILE,spec,protocol["cache"]["mob8"]["classifier_sha256"])
    archived = table(paths.BASE,"mobile")
    records = defaultdict(list)
    for j in range(0,200,10):
        path = root/f"{j:04d}.pt"
        if read(path.with_suffix(".json")) != [json_hash(protocol),file_hash(path)]:
            raise ValueError("Input hash mismatch")
        b = torch.load(path,weights_only=True,map_location="cpu")
        if list(b["ids"])!=protocol["ids"][j:j+10]:
            raise ValueError("Reordered inputs")
        for route in ("clean","res8_pgd","res8_autoattack","mob8_pgd","mob8_autoattack"):
            x,z = (b["views"][route][k] for k in ("x","z"))
            target, margin, scores = refs.template(x)
            full = refine(refs.base,z,target,torch.ones_like(margin))
            gated = refine(refs.base,z,target,(margin/.25).clamp(0,1))
            for reader, net in (("mobile",mobile),("resnet",refs.base)):
                logits = net(torch.cat([x,z,full,gated]))
                if not torch.isfinite(logits).all():
                    raise ValueError("Invalid logits")
                p = logits.argmax(1).reshape(4,-1)
                for i,sid in enumerate(b["ids"]):
                    if reader=="mobile":
                        for k, name in enumerate(("raw","ddim")):
                            if int(archived[route,name][sid]["prediction"])!=int(p[k,i]):
                                raise ValueError("Mobile predictions do not replay")
                    records[reader,route].append(dict(sample=sid,reader=reader,route=route,
                        label=int(b["labels"][i]),raw=int(p[0,i]),ddim=int(p[1,i]),template=int(p[2,i]),
                        gated=int(p[3,i]),bank=int(scores[i].argmax())))
        if j%50==0:
            print(j+10,flush=True)
    summary = []
    for (reader,route),rows in records.items():
        if [r["sample"] for r in rows]!=protocol["ids"]:
            raise ValueError("Missing samples")
        hit = {k:[r[k]==r["label"] for r in rows] for k in ("raw","ddim","bank","template","gated")}
        for method in hit:
            summary.append(dict(reader=reader,route=route,method=method,correct=sum(hit[method]),
                                **matched(hit[method],hit["ddim"])))
        print(reader,route,{k:sum(v) for k,v in hit.items()})
    write_rows(DOC/"transfer.csv",summary)
    write_rows(DOC/"transfer_predictions.csv",[r for group in records.values() for r in group])


if __name__=="__main__":
    main()
