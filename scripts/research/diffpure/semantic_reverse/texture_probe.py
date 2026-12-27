"""Audit what averaging discards. No optimization, no new diffusion trajectories or attack cases."""
from collections import defaultdict

import torch

import cohort as c
from cohort import s, structure, DEVICE
import noise_pair as draws
import panels
from advpur.research.diffpure.semantic_reverse import texture as tx

SEED = 27133
DEST = c.DOC/"texture"


@torch.no_grad()
def main():
    spec = s.setup(DEVICE)
    src = s.read(draws.DEST/"protocol.json")
    old, digest = c.val.previous(spec, DEVICE)
    nets = {"res": s.paths.classifier(spec, DEVICE), "other": old, "mob": panels.network(spec, "mob", DEVICE)}
    if (src["old"] != digest or src["model"]["classifier"] != spec["classifier"]["sha256"]
            or s.sha(draws.__file__) != src["code"]["noise_pair"] or src["validation"] != spec["splits"]["val"]):
        raise ValueError("Check draw provenance")
    data, identity = c.val.data.paired(spec, "val")
    if s.json_hash(data["ids"]) != src["samples"] or identity != src["source"]:
        raise ValueError("Different development inputs")
    index = torch.tensor(src["index"])
    mask = c.reference_masks.get(spec, "val", data["ids"])[index]
    gen = torch.Generator().manual_seed(SEED)
    signs = torch.randint(0, 2, (len(index), 1, 128, 128), generator=gen).float()*2-1
    meta = dict(parent=s.json_hash(src), seed=SEED, n=len(index), level=180, split="val", field=s.ct.fingerprint([signs]),
                readers=dict(res=src["model"]["classifier"], other=digest, mob=panels.checkpoint(spec, "mob")[1]),
                code=s.signatures(__file__, c.__file__, tx.__file__, panels.__file__), threshold=.25)
    rows, vote = [], []
    for j in range(0, len(index), s.BS):
        sl = slice(j, j+s.BS)
        packed = s.load(draws.ROOT/f"{j:04d}.pt", [s.json_hash(src), j])
        sid, labels = packed["ids"], data["y"][index[sl]].to(DEVICE)
        if sid != [data["ids"][i] for i in index[sl]]:
            raise ValueError("Missing or repeated cases")
        clean = data["raw"][index[sl]].to(DEVICE)
        area = mask[sl].to(DEVICE)
        masks = area, structure.masks(clean, area)
        transform = tx.basis(clean)
        for rt, images in packed["images"].items():
            first = images["single_180"].to(DEVICE)
            raw = images["raw"].to(DEVICE)
            for pair in ("anti", "double"):
                mean = images[pair+"_180"].to(DEVICE)
                variants = tx.variants(first, mean, signs[sl].to(DEVICE), transform)
                for name, net in nets.items():
                    z = net(first)+net(variants["second"].clamp(0, 1))
                    vote.extend(dict(route=rt, pair=pair, reader=name, sample=sid[i], label=int(labels[i]),
                                     pred=p) for i, p in enumerate(z.argmax(1).tolist()))
                for key, img in dict(raw=raw, **variants).items():
                    value = img.clamp(0, 1)
                    lo, hi = tx.split(value, transform)
                    rows.extend(c.measure(nets, rt, pair+"_"+key, value, raw, clean, masks, labels, sid,
                                          dc=255*value.mean((1, 2, 3)),
                                          low=structure.spread(lo-lo.mean((2, 3), keepdim=True)),
                                          high=structure.spread(hi), shift=structure.spread(value-mean),
                                          clip=(img != value).float().mean((1, 2, 3))))
    groups = defaultdict(list)
    for r in rows:
        groups[r["route"], r["method"]].append(r)
    table = []
    for (rt, method), vals in groups.items():
        if [v["sample"] for v in vals] != [data["ids"][i] for i in index]:
            raise ValueError("Unexpected order")
        hit = {k: sum(v[k] == v["label"] for v in vals) for k in nets}
        avg = {k: round(sum(v[k] for v in vals)/len(index), 7) for k in (*c.METRICS, "dc", "low", "high", "shift", "clip")}
        table.append(dict(route=rt, method=method, n=len(index), **hit, **avg))
        if rt == "clean":
            print(method, hit, *[round(avg[k], 3) for k in ("rmse", "ssim", "low", "high", "clip")])
    s.paths.write_once(DEST/"protocol.json", meta)
    s.write_rows(DEST/"items.csv", rows)
    s.write_rows(DEST/"scores.csv", table)
    s.write_rows(DEST/"votes.csv", vote)
    print("peak reserved MiB", s.gpu_memory(DEVICE))


if __name__ == "__main__":
    main()
