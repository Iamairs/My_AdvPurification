"""Development-only diagnostic. Clean images replace selected known errors; never used by inference."""
from collections import defaultdict
import sys
import time
import torch
from torch.nn import functional as F

import study as s
import diagnostics as val
import reference_masks
from advpur.research.diffpure.shared_restore import structure

DEST = s.DOC/"oracle"
FRACTIONS = (.0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)


def corrections(x, clean, support):
    delta = clean-x
    for rate in FRACTIONS:
        yield f"fraction_{rate:.1f}", x+rate*delta
    for k in (3, 5, 9, 17):
        mean = structure.mean_map(delta, k)
        yield f"mean{k}", (x+mean).clamp(0, 1)
        yield f"detail{k}", (clean-mean).clamp(0, 1)
    nearby = F.max_pool2d(support.float(), 11, 1, 5).bool()
    wider = F.max_pool2d(support.float(), 25, 1, 12).bool()
    dark = structure.masks(clean, support)
    for name, mask in (("strong", support), ("dark", dark), ("near", nearby), ("wide", wider)):
        yield name, torch.where(mask, clean, x)
        yield "except_"+name, torch.where(mask, x, clean)
        if name in ("near", "wide"):
            yield "translated_"+name, torch.where(mask.roll((38, -40), (-2, -1)), clean, x)


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    data, pairs = val.data.paired(spec, "val")
    previous, old = val.previous(spec, device)
    current = s.paths.classifier(spec, device)
    support = reference_masks.get(spec, "val", data["ids"])
    info = dict(inputs=pairs, old=old, res=spec["classifier"]["sha256"], source=s.sha(__file__),
                diagnostic="clean-only-oracle", support=s.json_hash(reference_masks.tag(spec, "val")),
                fractions=list(FRACTIONS), n=413, batch=20, device=device)
    s.paths.write_once(DEST/"protocol.json", info)
    rows = []
    start = time.monotonic()
    for rt, key, net in (("pgd", "raw_current", current), ("old", "raw_old", previous)):
        for j in range(0, 413, 20):
            sl = slice(j, j+20)
            x, clean, mask = data[key][sl].to(device), data["raw"][sl].to(device), support[sl].to(device)
            ids, label = data["ids"][sl], data["y"][sl].to(device)
            error = (clean-x).flatten(1)
            for name, restored in corrections(x, clean, mask):
                scores = net(restored)
                gap = scores.gather(1, label[:, None])[:, 0]-scores.masked_fill(F.one_hot(label, 10).bool(), -torch.inf).amax(1)
                pred = scores.argmax(1)
                d = (restored-x).flatten(1)
                norm = structure.spread(restored-clean)
                coverage = ((d*error).sum(1)/error.square().sum(1))
                for i, sid in enumerate(ids):
                    rows.append(dict(route=rt, method=name, sample=sid, label=int(label[i]), pred=int(pred[i]),
                                     gap=round(float(gap[i]), 6), rmse=round(float(norm[i]), 6),
                                     removed=round(float(coverage[i]), 6)))
            if j % 100 == 0:
                print(rt, j, round(time.monotonic()-start, 1), flush=True)
    by = defaultdict(list)
    for row in rows:
        by[row["route"], row["method"]].append(row)
    report = []
    for (rt, method), vals in by.items():
        if [v["sample"] for v in vals] != data["ids"]:
            raise ValueError("Invalid oracle cohort")
        report.append(dict(route=rt, method=method, n=413, correct=sum(v["label"] == v["pred"] for v in vals),
                            **{k: round(sum(v[k] for v in vals)/413, 5) for k in ("gap", "rmse", "removed")}))
    s.write_rows(DEST/"items.csv", rows)
    s.write_rows(DEST/"scores.csv", report)


if __name__ == "__main__":
    main(sys.argv[1])
