"""Evaluate smooth bias amplification with bounded correction on the whole development set."""
from collections import defaultdict
import sys
import time

import torch

import study as s
import dev_variants as var
import diagnostics as val
from advpur.research.diffpure.shared_restore import bias, structure

DEST = s.DOC/"bias"
ROOT = s.ROOT/"bias"


def settings():
    yield "base", dict(gain=1.)
    for k in (3, 5, 9, 17, 33):
        for gain in (2., 3., 4.):
            yield f"slow{k}_x{int(gain)}", dict(size=k, gain=gain, dc=gain)
    for gain in (2., 3., 4., 5.):
        yield "dc_"+str(int(gain)), dict(size=0, gain=1., dc=gain)
    for k in (5, 9, 17):
        for dc in (1., 3.):
            for high in (1., 1.5, 2.):
                name = f"guard{k}_dc{int(dc)}_hi{high:g}"
                yield name, dict(size=k, gain=3., dc=dc, detail=high, protect=1.)
    for k in (5, 9):
        for high in (2., 3.):
            for low in (1., 2., 3.):
                yield f"sharp{k}_hi{high:g}_lo{low:g}", dict(size=k, gain=low, detail=high, dc=low, mode="temperature")
    for k in (1.5, 2., 2.5):
        yield f"linear_{k:g}", dict(gain=k, detail=k, dc=k)
    yield "highonly", dict(gain=1., dc=1., detail=3., size=17, mode="temperature")


def prepare(head, meta):
    pack = {key: defaultdict(list) for key in val.ROUTES}
    for j in range(0, 413, s.BS):
        stored = val.batch(meta, j)
        for rt in val.ROUTES:
            item = stored["routes"][rt]
            for k, v in (("x", item["x"]), ("z", head(item["x"], item["f"])), ("y", stored["y"])):
                pack[rt][k].append(v)
    return {r: {k: torch.cat(v) for k, v in group.items()} for r, group in pack.items()}


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    teacher = s.paths.classifier(spec, device)
    test, old = val.previous(spec, device)
    meta = val.metadata()
    ident = s.read(s.DOC/"shared_val.json")["model"]
    head, checkpoint = var.fit.restored(var.fit.tag("mixed", "all", var.fit.SEED), "cpu", ident)
    samples, src = val.data.paired(spec, "val")
    ids = samples["ids"]
    support = val.reference_masks.get(spec, "val", ids)
    grid = dict(settings())
    info = dict(inputs=s.json_hash(meta), head=checkpoint, old=old, grid=grid, device=device,
                sample=src, code=s.signatures(__file__, val.__file__, bias.__file__, structure.__file__))
    s.paths.write_once(DEST/"protocol.json", info)
    pack = prepare(head, meta)
    start, table = time.monotonic(), []
    for rt, net in (("old", test), ("pgd", teacher), ("clean", teacher)):
        x, z, y = [pack[rt][k] for k in ("x", "z", "y")]
        if not torch.equal(y, samples["y"]):
            raise ValueError("Mismatched labels")
        clean = samples["raw"].to(device)
        area, dark = support.to(device), structure.masks(clean, support.to(device))
        for i, (name, keys) in enumerate(grid.items()):
            path, key = ROOT/f"{rt}_{i:03d}.pt", [s.json_hash(info), rt, name]
            if not s.valid(path, key):
                output, offset = [], 0
                for a, b in zip(x.split(32), z.split(32)):
                    sl = slice(offset, offset+len(a))
                    offset += len(a)
                    a, b = a.to(device), b.to(device)
                    img = bias.expand(a, b, **keys)
                    metrics = val.baseline.packed_metrics({"source": net}, img, y[sl].to(device), clean[sl], a,
                                                          (area[sl], dark[sl]))
                    for j, sid in enumerate(ids[sl]):
                        output.append(dict(sample=sid, label=int(y[sl][j]), route=rt, method=name,
                                           **{k: row[j] for k, row in metrics.items()}))
                s.save(path, output, key)
            values = s.load(path, key)
            if [r["sample"] for r in values] != ids:
                raise ValueError("Wrong validation alignment")
            correct = sum(r["label"] == r["source"] for r in values)
            metrics = {k: round(sum(r[k] for r in values)/413, 6) for k in values[0]
                       if k not in ("label", "method", "route", "sample", "source")}
            table.append(dict(route=rt, method=name, n=413, correct=correct, **metrics))
            if i % 10 == 0:
                print(rt, i, name, correct, round(time.monotonic()-start, 1), flush=True)
        s.write_rows(DEST/(rt+".csv"), [row for row in table if row["route"] == rt])
    s.write_rows(DEST/"scores.csv", table)


if __name__ == "__main__":
    main(sys.argv[1])
