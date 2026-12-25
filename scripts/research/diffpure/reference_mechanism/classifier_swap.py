"""Swap the observation network and the clean score target independently on fixed images."""
import sys
import time

import torch

from common import (DOC, OUT, begin, cat, gpu_memory, json_hash, load, paths, read,
                    read_csv, reg, ro, save, sha, tr, valid, write_rows)
from sweep import BS, cohort, filters
import transfer as tf
from transfer_transport_full import archives
from advpur.research.diffpure.reference_mechanism import mobile as mob

LEVELS = (180, 220)
ROUTES = ("clean", "res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack", "res4_pgd", "res4_autoattack")
MAP = dict(clean="clean", res8_pgd="pgd", res8_autoattack="aa")
CACHE = OUT/"classifier_swap"


def cases(spec, data, protocol):
    ids, y, views, noise = data
    ds = paths.split(spec, "test")
    caches = archives(spec, ds, paths.MOBILE)
    if {k: c.provenance for k, c in caches.items()} != protocol["cache"]:
        raise ValueError("Fixed source identity changed")
    result = {"clean": views["clean"]}
    for cache in caches.values():
        for rt in cache.arrays:
            result[rt] = cache.batch(rt, views["clean"], y, ids)
    assert set(result) == set(ROUTES)
    for k, rt in MAP.items():
        torch.testing.assert_close(result[k], views[rt], atol=0, rtol=0)
    lookup = {name: i for i, name in enumerate(ids)}
    for j in range(0, 200, 10):
        old = tf.inputs(protocol, j)
        index = [lookup[name] for name in old["ids"]]
        for rt in ROUTES:
            torch.testing.assert_close(old["views"][rt]["x"], result[rt][index], atol=0, rtol=0)
    return ids, y, result, noise


def verify():
    spec = begin("cpu")
    _, mobile, protocol, _ = tf.readers(spec, "cpu")
    ids, y, views, _ = cases(spec, cohort(spec, "test", "cpu"), protocol)
    x = views["clean"][:BS]
    stats, logits = mob.responses(mobile, x)
    torch.testing.assert_close(mobile(x), logits, atol=0, rtol=0)
    torch.testing.assert_close(mobile[1][-1](mob.select(stats, "4")[0][:, 0, :1024]), logits, atol=1e-5, rtol=1e-5)
    print("verified", len(ids), views.keys(), stats.shape, "labels", y.bincount().tolist())


@torch.no_grad()
def generate(device):
    spec = begin(device)
    net, mobile, protocol, _ = tf.readers(spec, device)
    pur = paths.purifier(spec, device)
    start = time.monotonic()
    for split in ("train", "test"):
        data = cohort(spec, split, device)
        ids, y, views, noise = data if split == "train" else cases(spec, data, protocol)
        meta = dict(source=json_hash(spec), cache=json_hash(protocol["cache"]), split=split, ids=json_hash(ids),
                    batch=BS, device=device, levels=list(LEVELS), n=len(ids), torch=str(torch.__version__),
                    script=sha(__file__), code=sha(mob.__file__), filters=sha(filters.__file__),
                    trajectory=sha(tr.__file__), mobile=sha(paths.MOBILE), regression=sha(ro.__file__),
                    routes=list(ROUTES if split == "test" else ("clean",)), stages=list(mob.STAGES))
        paths.write_once(DOC/f"swap_{split}.json", meta)
        for level in LEVELS:
            for rt in meta["routes"]:
                path, identity = CACHE/f"{split}_{level}_{rt}.pt", [json_hash(meta), level, rt]
                if not valid(path, identity):
                    chunks = []
                    for j in range(0, len(ids), BS):
                        sl = slice(j, j+BS)
                        x = views[rt][sl].to(device)
                        z = filters.transform(f"dm_{level}", pur, x, noise[sl].to(device))
                        a, deep = tr.responses(net, z)
                        b, logits = mob.responses(mobile, z)
                        if j == 0:
                            torch.testing.assert_close(logits, mobile(z), atol=0, rtol=0)
                        states = dict(res=a, mob=b, first_res=net.backbone.fc(deep),
                                      first_mob=logits, raw_res=net(x), raw_mob=mobile(x))
                        if not all(torch.isfinite(v).all() for v in states.values()):
                            raise ValueError("Invalid features")
                        chunks.append({k: v.cpu() for k, v in states.items()})
                    save(path, dict(ids=ids, labels=y, **cat(chunks)), identity)
                print(split, level, rt, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify()
    else:
        generate(sys.argv[1])
