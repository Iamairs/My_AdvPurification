"""Paired full-train and validation DDIM observations with shared random fields."""
import argparse
from pathlib import Path
import time

import torch

from paths import (OUT, PAIRS, atomic_json, classifier, file_hash, init, json_hash, purifier,
                   read, source, split, write_once)
from data import gpu_memory, save, since, valid
from advpur.common.attacks.pgd import pgd_eot
from advpur.common.data import PairedDataset
from advpur.research.diffpure.aspect_discrimination import chain


def collect(spec, pur, net, name, device, bs):
    start = time.monotonic()
    ds = split(spec, name)
    pairs = PairedDataset(ds, PAIRS)
    recipe = pairs.manifest["recipe"]
    cfg = recipe["attack"]
    if (cfg["steps"] != 10 or cfg["epsilon"] != 8/255 or cfg["norm"] != "linf"
            or recipe["source_fingerprints"][name]["content_sha256"] != ds.content_sha256
            or pairs.manifest["role"] != "adversarial"):
        raise ValueError("Incompatible train/val attack")
    n_draw = 2 if name=="train" else 1
    seed = 736000 if name=="train" else 786000
    folder = OUT / "cache" / name
    protocol = dict(source=json_hash(spec), old_manifest=file_hash(PAIRS/"manifest.json"),
                    old_sha=recipe["attack_classifier"]["sha256"], current_sha=spec["classifier"]["sha256"],
                    config=cfg, batch=bs, split=name, device=device, seed=seed, n_draw=n_draw,
                    ids=[r["output"] for r in ds.records], code=file_hash(Path(__file__)),
                    chain=file_hash(Path(chain.__file__)))
    write_once(folder/"protocol.json", protocol)
    key = json_hash(protocol)
    for j in range(0, len(ds), bs):
        path = folder/f"{j:04d}.pt"
        if valid(path, [key,j]):
            continue
        x, old, y, ids = zip(*(pairs[i] for i in range(j,min(j+bs,len(ds)))))
        if list(ids) != protocol["ids"][j:j+bs]:
            raise ValueError("Wrong sample identity")
        x, old, y = torch.stack(x).to(device), torch.stack(old).to(device), torch.tensor(y,device=device)
        torch.manual_seed(seed+j)
        curr = pgd_eot(net, x, y, cfg)
        if max(float((adv-x).abs().max()) for adv in (old,curr)) > 8/255+2e-6:
            raise ValueError("Attack budget exceeded")
        pack = dict(ids=list(ids), y=y.cpu(), raw=x.cpu(), raw_old=old.cpu(), raw_current=curr.cpu())
        with torch.no_grad():
            for k in range(n_draw):
                gen = torch.Generator(device=device).manual_seed(seed+10000*(k+1)+j)
                noise = torch.randn(x.shape, device=device, generator=gen)
                for route,v in (("clean",x),("old",old),("current",curr)):
                    z = chain.ddim(pur, v, noise)
                    if not torch.isfinite(z).all():
                        raise ValueError("Nonfinite DDIM output")
                    pack[route+("_2" if k else "")] = z.cpu()
        save(path, pack, [key,j])
        state = dict(split=name, done=j+len(x), n=len(ds), seconds=since(start), peak=gpu_memory(device))
        atomic_json(folder/"progress.json",state)
        if j%(bs*5)==0 or j+len(x)==len(ds):
            print(state, flush=True)
    atomic_json(folder/"complete.json", dict(protocol=key,seconds=since(start),peak=gpu_memory(device)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",required=True)
    p.add_argument("--batch",type=int,default=32)
    args = p.parse_args()
    init(args.device,.24)
    spec = source()
    net, pur = classifier(spec,args.device), purifier(spec,args.device)
    for name in ("val","train"):
        collect(spec,pur,net,name,args.device,args.batch)
