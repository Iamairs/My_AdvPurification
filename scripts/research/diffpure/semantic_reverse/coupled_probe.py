"""Matched validation pilot: enforce a common image along both DDIM paths."""
import math
import time
from collections import defaultdict

import torch

import cohort as c
from cohort import s, structure, DEVICE
import noise_pair as draws
import power_probe as endpoint
import panels
from advpur.research.diffpure.semantic_reverse import coupled, power, texture

DEST = c.DOC/"coupled"
ROOT = c.ROOT/"coupled"


@torch.no_grad()
def main():
    start = time.monotonic()
    spec, model, nets, meta = c.init()
    nets["mob"] = panels.network(spec, "mob", DEVICE)
    src = s.read(draws.DEST/"protocol.json")
    data, identity = c.val.data.paired(spec, "val")
    if (s.json_hash(data["ids"]) != src["samples"] or identity != src["source"]
            or s.sha(draws.__file__) != src["code"]["noise_pair"] or any(src[k] != v for k, v in meta.items())):
        raise ValueError("Incompatible source")
    index = torch.tensor(src["index"])
    ids, y = [data["ids"][i] for i in index], data["y"][index]
    mask = c.reference_masks.get(spec, "val", data["ids"])[index]
    inputs = endpoint.load_anchors(src, ids)
    eta = draws.fit.fields(data["raw"], src["reference_seed"])
    extra = draws.fit.fields(data["raw"], src["independent_seed"])
    field = c.val.data.noise(data, "val", DEVICE)
    if src["fields"] != s.ct.fingerprint([field, eta, extra]):
        raise ValueError("Noise mismatch")
    meta.update(parent=s.json_hash(src), n=len(index), level=180, split="val", index=index.tolist(),
                steps=20, endpoint=[10, .6], mob=panels.checkpoint(spec, "mob")[1],
                code=s.signatures(__file__, c.__file__, coupled.__file__, power.__file__, panels.__file__,
                                  draws.op.__file__, texture.__file__, endpoint.__file__))
    s.paths.write_once(DEST/"protocol.json", meta)
    rows, trace = [], []
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        labels, sid = y[sl].to(DEVICE), ids[sl]
        clean = inputs["clean"]["raw"][sl].to(DEVICE)
        noise = field[index[sl]].to(DEVICE)
        area = mask[sl].to(DEVICE)
        masks = area, structure.masks(clean, area)
        packed = {}
        for rt, record in inputs.items():
            raw, first, avg = [record[k][sl].to(DEVICE) for k in ("raw", "single_180", "anti_180")]
            vector = draws.cues.early(model, raw, eta[index[sl]].to(DEVICE))[1]
            terminal = power.controls(first, avg, raw)["rms_mean"].clamp(0, 1)
            images = {"first": first, "mean": avg, "rms_mean": terminal}
            for key, keep in (("coupled_mean", False), ("coupled_power", True)):
                history = []

                def observe(k, i, a, b, pos, neg, z):
                    factor = math.sqrt(1-float(model.purifier.process.alphas_cumprod[i]))
                    discrepancy = ((a-b)-2*factor*noise).abs().amax()
                    high = structure.spread(texture.split(z, texture.basis(z))[1])
                    history.append(torch.stack([discrepancy, structure.spread(z-clean).mean(),
                                                structure.spread((pos-neg)*.5).mean(), high.mean()]))

                images[key] = coupled.reverse(model.purifier, raw, noise, keep, observe)
                stats = torch.stack(history)
                if len(stats) != 20 or not torch.isfinite(stats).all() or stats[:, 0].max() > 2e-5:
                    raise ValueError("Broken paired-state identity")
                for k, (drift, rmse, change, high) in enumerate(stats.tolist()):
                    trace.append(dict(route=rt, method=key, start=j, step=k+1, mismatch=drift,
                                      rmse=rmse, half_difference=change, high=high))
            images.update({k+"_pair": model.correct(z, vector) for k, z in images.items()})
            for name in ("first", "mean"):
                key = "single_180_pair" if name == "first" else "anti_180_pair"
                torch.testing.assert_close(images[name+"_pair"], record[key][sl].to(DEVICE), atol=0, rtol=0)
            for name, z in images.items():
                rows.extend(c.measure(nets, rt, name, z, raw, clean, masks, labels, sid,
                                      high=structure.spread(texture.split(z, texture.basis(z))[1])))
            packed[rt] = {k: v.cpu() for k, v in images.items()}
        s.save(ROOT/f"{j:04d}.pt", dict(images=packed, ids=sid), [s.json_hash(meta), j])
        print("coupled", j+s.BS, round(time.monotonic()-start, 1), flush=True)
    groups = defaultdict(list)
    for r in rows:
        groups[r["route"], r["method"]].append(r)
    table = []
    for (rt, method), vals in groups.items():
        if [v["sample"] for v in vals] != ids:
            raise ValueError("Unexpected order")
        hit = {k: sum(v[k] == v["label"] for v in vals) for k in nets}
        avg = {k: round(sum(v[k] for v in vals)/len(index), 7) for k in (*c.METRICS, "high")}
        table.append(dict(route=rt, method=method, n=len(index), **hit, **avg))
        if method.startswith("coupled"):
            print(rt, method, hit, *[round(avg[k], 3) for k in ("rmse", "ssim", "high")])
    s.write_rows(DEST/"items.csv", rows)
    s.write_rows(DEST/"scores.csv", table)
    s.write_rows(DEST/"trace.csv", trace)
    print("peak reserved MiB", s.gpu_memory(DEVICE))


if __name__ == "__main__":
    main()
