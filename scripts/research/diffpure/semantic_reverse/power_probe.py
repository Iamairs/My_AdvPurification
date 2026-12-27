"""Cross the recipient mean and donor half-difference. Include aligned phase/power controls."""
from collections import defaultdict

import torch

import cohort as c
from cohort import s, structure, replacement, DEVICE
import noise_pair as draws
import panels
from advpur.research.diffpure.semantic_reverse import power, texture

SEED = 27134
DEST = c.DOC/"power"


def load_anchors(meta, ids):
    records = []
    for j in range(0, len(ids), s.BS):
        row = s.load(draws.ROOT/f"{j:04d}.pt", [s.json_hash(meta), j])
        if row["ids"] != ids[j:j+s.BS]:
            raise ValueError("Wrong pairing")
        records.append(row["images"])
    return {rt: {k: torch.cat([b[rt][k] for b in records]) for k in ("raw", "single_180", "anti_180",
                                                                     "single_180_pair", "anti_180_pair")}
            for rt in c.val.ROUTES}


def choices(first, avg, raw, other):
    yield "first", first
    yield "mean", avg
    yield "shift", avg+(first-avg).roll(64, -1)
    for k, diff in other.items():
        yield k, avg+diff
    yield from power.controls(first, avg, raw).items()


@torch.no_grad()
def main():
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
    inputs = load_anchors(src, ids)
    eta = draws.fit.fields(data["raw"], src["reference_seed"])[index]
    donors = {k: replacement.permutation(y, k, SEED) for k in ("within", "between")}
    meta.update(parent=s.json_hash(src), seed=SEED, n=len(index), level=180, split="val", index=index.tolist(),
                donor={k: v.tolist() for k, v in donors.items()}, mob=panels.checkpoint(spec, "mob")[1],
                code=s.signatures(__file__, c.__file__, power.__file__, texture.__file__, panels.__file__, replacement.__file__))
    rows = []
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        labels, sid = y[sl].to(DEVICE), ids[sl]
        clean = inputs["clean"]["raw"][sl].to(DEVICE)
        area = mask[sl].to(DEVICE)
        masks = area, structure.masks(clean, area)
        for rt, record in inputs.items():
            raw, first, avg = [record[k][sl].to(DEVICE) for k in ("raw", "single_180", "anti_180")]
            vector = draws.cues.early(model, raw, eta[sl].to(DEVICE))[1]
            other = {k: (record["single_180"][v[sl]]-record["anti_180"][v[sl]]).to(DEVICE) for k, v in donors.items()}
            for name, value in choices(first, avg, raw, other):
                image = value.clamp(0, 1)
                corrected = model.correct(image, vector)
                if name in ("first", "mean"):
                    key = "single_180_pair" if name == "first" else "anti_180_pair"
                    torch.testing.assert_close(corrected, record[key][sl].to(DEVICE), atol=0, rtol=0)
                for method, z in ((name, image), (name+"_pair", corrected)):
                    rows.extend(c.measure(nets, rt, method, z, raw, clean, masks, labels, sid,
                                          donor=y[donors["between"][sl]].to(DEVICE),
                                          clip=(value != image).float().mean((1, 2, 3)),
                                          high=structure.spread(texture.split(z, texture.basis(z))[1])))
        print("power", j+s.BS, flush=True)
    groups = defaultdict(list)
    for r in rows:
        groups[r["route"], r["method"]].append(r)
    table = []
    for (rt, method), vals in groups.items():
        if [v["sample"] for v in vals] != ids:
            raise ValueError("Unexpected order")
        hit = {k: sum(v[k] == v["label"] for v in vals) for k in nets}
        donor = {k+"_donor": sum(v[k] == v["donor"] for v in vals) if method.startswith("between") else ""
                 for k in nets}
        avg = {k: round(sum(v[k] for v in vals)/len(index), 7) for k in (*c.METRICS, "clip", "high")}
        table.append(dict(route=rt, method=method, n=len(index), **hit, **donor, **avg))
        if not method.endswith("_pair"):
            print(rt, method, hit, *[round(avg[k], 3) for k in ("rmse", "ssim", "high", "clip")])
    s.paths.write_once(DEST/"protocol.json", meta)
    s.write_rows(DEST/"items.csv", rows)
    s.write_rows(DEST/"scores.csv", table)
    print("peak reserved MiB", s.gpu_memory(DEVICE))


if __name__ == "__main__":
    main()
