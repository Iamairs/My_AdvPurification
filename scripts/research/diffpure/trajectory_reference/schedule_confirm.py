"""Confirm frozen DDIM guidance schedules on the next 100 original noise draws."""
import sys
import time
from pathlib import Path

import torch

from capture import (atomic_json, fetch, file_hash, gpu_memory, init, json_hash, load,
                     paths, read, save, source, valid, write_rows)
from fixed_first import ROUTES, observations, readout
from schedule_a import BS, CACHE, DEST, N, batch_rows
from schedule_b import PLANS, guide, layer_guidance


@torch.no_grad()
def main(device):
    init(device, .18)
    spec = source()
    data, first = observations(spec, "test")
    keys = data["ids"][N:2*N]
    a, b = read(DEST/"A.json"), read(DEST/"B.json")
    assert a["ids"] == data["ids"][:N] and a["source"] == json_hash(spec)
    assert b["parent"] == json_hash(a) and not set(keys).intersection(a["ids"])
    assert b["module"] == file_hash(Path(guide.__file__))
    assert b["guidance"] == file_hash(Path(layer_guidance.__file__))
    assert b["readout"] == file_hash(Path(readout.__file__))
    assert data["y"][N:2*N].bincount().tolist() == [10]*10
    train = fetch(spec, "train", "clean")
    assert not set(keys).intersection(train["ids"])
    reference = readout.FirstStepReference(train["stats"][:, 1], train["deep"][:, 0]).eval().to(device)
    net, pur = paths.classifier(spec, device).eval(), paths.purifier(spec, device)
    rng = torch.Generator(device=device).manual_seed(a["seed"])
    noise = torch.cat([torch.randn((BS, 1, 128, 128), generator=rng, device=device)
                       for _ in range(0, 2*N, BS)])
    dest = DEST/"confirm"
    dest.mkdir(exist_ok=True)
    meta = dict(parent=json_hash(b), ids=keys, script=file_hash(Path(__file__)), device=device)
    paths.write_once(dest/"protocol.json", meta)
    start = time.monotonic()
    for name in PLANS:
        rows = []
        for j in range(N, 2*N, BS):
            identity = [json_hash(meta), name, j]
            path = CACHE/"confirm"/name/f"{j:04d}.pt"
            if not valid(path, identity):
                block = []
                sl = slice(j, j+BS)
                for route, key in ROUTES.items():
                    x, base = data[key][sl].to(device), data[route][sl].to(device)
                    z, target, gain = guide.guided(pur, net, reference, x, noise[sl], name)
                    cached, _ = reference.from_stats(first[route][sl].to(device), net.backbone.fc)
                    torch.testing.assert_close(target, cached, rtol=1e-5, atol=1e-5)
                    if name == "B0":
                        torch.testing.assert_close(z, base, atol=0, rtol=0)
                    batch = batch_rows(name, route, data, sl, net, z, base)
                    for row, cls, weight in zip(batch, net.backbone.fc(target).argmax(1).tolist(), gain.tolist()):
                        row.update(reference=cls, gain=weight)
                    block.extend(batch)
                save(path, block, identity)
            rows.extend(load(path, identity))
        write_rows(dest/f"{name}.csv", rows)
        print(name, [sum(r["pred"] == r["label"] for r in rows if r["route"] == k)
                     for k in ROUTES], round(time.monotonic()-start, 2), flush=True)
    atomic_json(dest/"complete.json", dict(protocol=json_hash(meta), peak_mib=gpu_memory(device),
                                         seconds=round(time.monotonic()-start, 2)))


if __name__ == "__main__":
    main(sys.argv[1])
