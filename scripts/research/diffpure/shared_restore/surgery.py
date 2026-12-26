"""Interventions on the pixel edits, using clean images for explanation only."""
from collections import defaultdict
import sys
import time

import torch

import study as s
import dev_variants as variants
import diagnostics as val
from advpur.research.diffpure.shared_restore import calibration as ca, interventions as ops, guided

DEST = s.DOC/"surgery"
ROOT = s.ROOT/"surgery"


def records(nets, rt, images, x, y, ids, clean, area):
    for method, z in images:
        alternatives, annotations = ops.diagnostics(x, z, clean, area)
        columns = dict(annotations)
        for tag, img in alternatives.items():
            for name, net in nets.items():
                columns[name+"_"+tag] = net(img).argmax(1)
            columns["rmse_"+tag] = (img-clean).square().flatten(1).mean(1).sqrt()*255
        data = {k: ([round(v, 6) for v in x.tolist()] if x.is_floating_point() else x.tolist())
                for k, x in columns.items()}
        for i, sid in enumerate(ids):
            yield dict(route=rt, method=method, sample=sid, label=int(y[i]), **{k: row[i] for k, row in data.items()})


def summary(rows, names, n):
    groups = defaultdict(list)
    for r in rows:
        groups[r["route"], r["method"]].append(r)
    scores, directions = [], []
    for (rt, method), vals in groups.items():
        if len({r["sample"] for r in vals}) != n or len(vals) != n:
            raise ValueError("Unpaired interventions")
        tag = dict(route=rt, method=method, n=n)
        fields = ("coefficient", "useful", "rest", "ortho", "inside_energy", "toward_fraction", "overshot_fraction")
        directions.append(dict(**tag, **{k: round(sum(r[k] for r in vals)/n, 6) for k in fields}))
        for src in [k[5:] for k in vals[0] if k.startswith("rmse_")]:
            metrics = {name: sum(r[name+"_"+src] == r["label"] for r in vals) for name in names}
            scores.append(dict(**tag, part=src, rmse=round(sum(r["rmse_"+src] for r in vals)/n, 6), **metrics))
    return dict(scores=scores, directions=directions)


def selected(model, head, d, other):
    x, ref = d["x"], d["v"]
    z = head(x, d["f"])
    yield "pair", d["pair"]
    yield "short", guided.corrected(model.classifier, x, d["low8"], ref)
    yield "shuffle", guided.corrected(model.classifier, x, d["low8"], other)
    yield "spatial", z
    yield "agree", ca.iterate(model.classifier, x, z, ref)


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    model, identity = s.model(spec, device)
    test, old = val.previous(spec, device)
    head, key = variants.fit.restored(variants.fit.tag("mixed", "all", variants.fit.SEED), device, identity)
    nets = dict(res=model.classifier, other=test)
    meta = val.metadata()
    reference, perm = variants.reference_controls(meta)
    info = dict(inputs=s.json_hash(meta), head=key, old=old, permutation=s.json_hash(perm.tolist()),
                diagnostic_only=True, code=s.signatures(__file__, val.__file__, ops.__file__, ca.__file__, guided.__file__))
    s.paths.write_once(DEST/"protocol.json", info)
    output, start = [], time.monotonic()
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        if rt == "clean":
            continue
        path, stamp = ROOT/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, stamp):
            images = selected(model, head, d, reference[rt][j:j+s.BS].to(device))
            part = list(records(nets, rt, images, d["x"], y, ids, clean, masks[0]))
            s.save(path, part, stamp)
        output.extend(s.load(path, stamp))
        if rt == "old" and j % 100 == 0:
            print(j, round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    s.write_rows(DEST/"items.csv", output)
    for name, table in summary(output, nets, 413).items():
        s.write_rows(DEST/(name+".csv"), table)


if __name__ == "__main__":
    main(sys.argv[1])
