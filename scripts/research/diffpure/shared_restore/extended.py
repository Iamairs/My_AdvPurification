"""Generate the shared-DDIM controls for the additional frozen archives, without reading their accuracy."""
import sys
import time

import torch

import study as s
import panels
import collect_shared as collect

EXTRA = panels.VIEWS[len(s.TEST):]
ROOT = s.ROOT/"extended"
DEST = s.DOC/"extended"


def config(info):
    return dict(control=s.json_hash(info), routes=list(EXTRA),
                panel=s.json_hash(s.read(panels.DEST/"protocol.json")), code=s.sha(__file__))


def batch(meta, j):
    return s.load(ROOT/f"{j:04d}.pt", [s.json_hash(meta), j])


def all_records(info, meta, j):
    primary = collect.batch(info, j)
    other = batch(meta, j)
    if (primary["ids"] != other["ids"] or not torch.equal(primary["y"], other["y"])
            or tuple(primary["records"]) != s.TEST or tuple(other["records"]) != EXTRA):
        raise ValueError("Unpaired source groups")
    primary["records"].update(other["records"])
    return primary


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    model, identity = s.model(spec, device)
    ids, y, views, field = s.cohort(spec, "test", device)
    info = collect.metadata("test")
    if (collect.config(spec, identity, "test", ids, y, field) != info or panels.VIEWS[:len(s.TEST)] != s.TEST
            or s.read(s.DOC/"shared_test_complete.json")["protocol"] != s.json_hash(info)):
        raise ValueError("Different primary group")
    data = panels.pack()
    if data["ids"] != ids or not torch.equal(data["y"], y):
        raise ValueError("Unmatched test split")
    for route in s.TEST:
        torch.testing.assert_close(data["views"][route], views[route], atol=0, rtol=0)
    meta = config(info)
    s.paths.write_once(DEST/"protocol.json", meta)
    start = time.monotonic()
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        path, key = ROOT/f"{j:04d}.pt", [s.json_hash(meta), j]
        if not s.valid(path, key):
            eps = field[sl].to(device)
            records = {}
            for route in EXTRA:
                x = data["views"][route][sl].to(device)
                up, vp = model.observe(x, eps)
                um, vm = model.observe(x, -eps)
                base = model.generate(x, eps)
                paired = model.correct(base, .5*(vp+vm))
                values = dict(plus=up, minus=um, vplus=vp, vminus=vm, ddim=base, pair2=paired)
                if not all(torch.isfinite(z).all() for z in values.values()):
                    raise ValueError(f"Bad observation {route} {j}")
                if j == 0:
                    torch.testing.assert_close(paired, model(x, eps), atol=0, rtol=0)
                records[route] = {k: v.cpu() for k, v in values.items()}
            s.save(path, dict(ids=ids[sl], y=y[sl], records=records), key)
        part = batch(meta, j)
        if part["ids"] != ids[sl] or not torch.equal(part["y"], y[sl]) or tuple(part["records"]) != EXTRA:
            raise ValueError("Different order")
        if j % 200 == 0 or j+s.BS >= len(ids):
            print(j, len(ids), round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    s.paths.write_once(DEST/"complete.json", dict(protocol=s.json_hash(meta), n=len(ids), total=len(ids)*len(EXTRA)))


if __name__ == "__main__":
    main(sys.argv[1])
