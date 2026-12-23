"""Rebuild references without the chip or its immediate azimuth neighbors."""
from pathlib import Path

import torch

from experiment import dev_data, file_hash, init, json_hash, load, save, source, write_rows
from fit import get_records
from improve_bank import optimize, t
from v3_cache import DEST, OUT
from data import valid

N = 4
PHASE = 3.25
GAP = .75


def folds(data):
    records = get_records()
    if [r["sample"] for r in records] != data["ids"]:
        raise ValueError("Train split changed")
    angles = torch.tensor([r["az"] for r in records], dtype=torch.float64)
    for f in range(N):
        a = (angles-PHASE-f*15/N).remainder(15)
        ix = torch.where((a>=15/N+GAP) & (a<15-GAP))[0]
        test = torch.where(a<15/N)[0]
        dist = (angles[ix,None]-angles[test]+180).remainder(360).sub(180).abs()
        same = data["y"][ix,None] == data["y"][test]
        minimum = float(dist[same].min())
        if minimum<GAP-1e-8:
            raise ValueError("Angular gap violated")
        yield f, ix, test, minimum, [records[i] for i in ix]


def identity(spec, f, ix, test):
    return [json_hash(spec), file_hash(Path(__file__)), f, json_hash(ix.tolist()), json_hash(test.tolist())]


def main():
    init("cpu", .1)
    spec = source()
    data = dev_data(spec,"train")
    rows = []
    for f, ix, test, minimum, group in folds(data):
        path = OUT/f"fold_{f}.pt"
        key = identity(spec,f,ix,test)
        if not valid(path,key):
            tr = {k:data[k][ix] for k in ("raw","y")}
            pack = t.make_weights(tr["raw"],group,48,"angle",24,0,.3)
            w = optimize(tr,pack)["dynamic300"]
            save(path,dict(weights=w,membership=pack["membership"]),key)
        load(path,key)
        rows.append(dict(fold=f, n=len(ix), held=len(test), min_angle=minimum,
                         train=key[-2], holdout=key[-1], bank=file_hash(path)))
        print(rows[-1],flush=True)
    write_rows(DEST/"folds.csv",rows)


if __name__=="__main__":
    main()
