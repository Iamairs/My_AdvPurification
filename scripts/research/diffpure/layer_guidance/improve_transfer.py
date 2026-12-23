"""Evaluate the edited image on an independent reader and against the paired clean chip."""
import csv
from collections import defaultdict

import torch

from experiment import DOC, file_hash, init, json_hash, paths, read, restore, source, write_rows
from improve_bank import DEST, cg, restore_selected, t
from audit_transport_geometry import mobile_classifier
from summarize_adaptive import matched
from advpur.research.diffpure.guidance_shrinkage import shrink_edit


@torch.no_grad()
def main():
    init("cpu", .1)
    spec = source()
    refs = restore(spec, "cpu")
    banks, choice = restore_selected(spec)
    bank = t.TemplateClassifier(banks[choice])
    old = cg.Continuous(refs.base, bank, refs.centroids, mode="constant")
    new = cg.Continuous(refs.base, bank, refs.centroids)
    root = paths.BASE / "transfer"
    protocol = read(root / "protocol.json")
    if json_hash(spec) != protocol["source"] or json_hash(protocol) != read(paths.BASE / "transfer.json")["protocol"]:
        raise ValueError("Incompatible cohort")
    mobile = mobile_classifier(paths.MOBILE, spec, protocol["cache"]["mob8"]["classifier_sha256"])
    with (DOC / "transfer_predictions.csv").open(encoding="utf-8") as stream:
        prior = {(r["sample"], r["reader"], r["route"]): r for r in csv.DictReader(stream)}
    groups = defaultdict(list)
    for j in range(0, len(protocol["ids"]), 10):
        path = root / f"{j:04d}.pt"
        if read(path.with_suffix(".json")) != [json_hash(protocol), file_hash(path)]:
            raise ValueError("Changed input")
        b = torch.load(path, weights_only=True, map_location="cpu")
        if list(b["ids"]) != protocol["ids"][j:j+10]:
            raise ValueError("Reordered inputs")
        clean = b["views"]["clean"]["x"]
        truth = cg.unit(cg.encode(refs.base, clean)[0][-1])
        for route in ("clean", "res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack"):
            x, z = (b["views"][route][k] for k in ("x", "z"))
            variants = dict(ddim=z, constant=old.edit(x, z), continuous=new.edit(x, z))
            variants["shrink"], _ = shrink_edit(bank(x), z, variants["continuous"])
            variants["raw"] = x
            for name, image in variants.items():
                deep, logits = cg.encode(refs.base, image)
                other = mobile(image)
                if not torch.isfinite(logits).all() or not torch.isfinite(other).all():
                    raise ValueError("Invalid reader logits")
                rms = (image - clean).flatten(1).square().mean(1).sqrt() * 255
                cosine = (cg.unit(deep[-1]) * truth).sum(1)
                for i, sid in enumerate(b["ids"]):
                    row = dict(sample=sid, route=route, method=name, label=int(b["labels"][i]),
                               resnet=int(logits[i].argmax()), mobile=int(other[i].argmax()),
                               clean_rmse=float(rms[i]), clean_cos=float(cosine[i]))
                    for reader in ("resnet", "mobile"):
                        archived = prior[sid, reader, route]
                        if (row["label"] != int(archived["label"]) or
                                (name in ("ddim", "raw") and row[reader] != int(archived[name]))):
                            raise ValueError("Baseline predictions changed")
                    groups[route, name].append(row)
        if j % 50 == 0:
            print(j+10, flush=True)
    summary = []
    for (route, name), rows in groups.items():
        if [r["sample"] for r in rows] != protocol["ids"]:
            raise ValueError("Incomplete transfer set")
        for reader in ("resnet", "mobile"):
            hits = [r[reader] == r["label"] for r in rows]
            baseline = [r[reader] == r["label"] for r in groups[route, "ddim"]]
            summary.append(dict(route=route, method=name, reader=reader, correct=sum(hits),
                                clean_rmse=sum(r["clean_rmse"] for r in rows)/len(rows),
                                clean_cos=sum(r["clean_cos"] for r in rows)/len(rows),
                                **matched(hits, baseline)))
        print(route, name, [r["correct"] for r in summary[-2:]], flush=True)
    write_rows(DEST / "transfer.csv", summary)
    write_rows(DEST / "transfer_images.csv", [r for rows in groups.values() for r in rows])


if __name__ == "__main__":
    main()
