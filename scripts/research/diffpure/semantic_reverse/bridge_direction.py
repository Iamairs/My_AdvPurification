"""Post-hoc equal-RMS controls and teacher interpolation. Uses paired clean chips for diagnosis only."""
import argparse
import time

import torch
from torch.nn import functional as F

import bridge_score as scoring
from bridge_score import c, gen, s, DEST, DEVICE

OUT = DEST/"direction"
FRACTIONS = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def rms(z):
    return z.flatten(1).square().mean(1).sqrt()*255


def toward(base, end, size):
    length = rms(end-base)
    if (size < 0).any() or (length <= 0).any() or (length+1e-5 < size).any():
        raise ValueError("This direction cannot be matched by shortening the actual move")
    z = torch.lerp(base, end, (size/length).clamp_max(1)[:, None, None, None])
    torch.testing.assert_close(rms(z-base), size, atol=1e-5, rtol=2e-6)
    return z


def variants(clean, z):
    start, target = z["base"], clean["base"]
    yield "B", z["B"]
    yield "C", z["C"]
    # Fixed training baseline. Match the size separately for each query, shortening only.
    lengths = [rms(z[k]-start) for k in ("B", "C")]
    common = torch.minimum(*lengths)
    yield "B_matched", toward(start, z["B"], common)
    yield "C_matched", toward(start, z["C"], common)
    yield "target_matched", toward(start, target, common)
    yield "target_C_size", toward(start, target, lengths[1])
    for pct in FRACTIONS:
        yield f"target_{pct:03d}", torch.lerp(start, target, pct/100)


def metrics(image, orig, target, clean, net, y):
    move = image-orig
    ideal = target-orig
    target_rms = rms(ideal)
    scores = net(image)
    gap = scores.gather(1, y[:, None])[:, 0]-scores.masked_fill(F.one_hot(y, 10).bool(), -torch.inf).amax(1)
    proj = (move*ideal).flatten(1).sum(1)/ideal.flatten(1).square().sum(1)
    cosine = F.cosine_similarity(move.flatten(1), ideal.flatten(1))
    return dict(pred=scores.argmax(1), gap=gap, correct=scores.argmax(1) == y, size=rms(move),
                distance=rms(image-target), rmse=rms(image-clean), projection=proj, cosine=cosine,
                ideal_size=target_rms, perpendicular=rms(move-proj[:, None, None, None]*ideal))


@torch.no_grad()
def main(args):
    device = "cpu" if args.cpu else DEVICE
    data, _, nets, groups, meta = scoring.setup(device, ("A", "B", "C"))
    meta.update(stage="development post hoc paired geometry only", source=s.sha(__file__),
                interpolation=list(FRACTIONS), origin="base on perturbed", target="base on clean",
                match="smaller of |B-base| and |C-base| per chip", readers_used=["res", "other"])
    start = time.monotonic()
    table = []
    for j in range(0, len(data["y"]), s.BS):
        ids, labels, outputs, _, _ = scoring.unpack(groups, data, j)
        clean = {k: v.to(device) for k, v in outputs["clean"].items()}
        y = labels.to(device)
        for rt, r in (("pgd", "res"), ("old", "other")):
            z = {k: v.to(device) for k, v in outputs[rt].items()}
            for kind, image in variants(clean, z):
                cols = metrics(image, z["base"], clean["base"], clean["raw"], nets[r], y)
                table.extend(scoring.rows(ids, labels, rt, kind, cols, reader=r))
        if args.smoke:
            print("smoke", len(table), table[0])
            return
        if j % 100 == 0 or len(ids) != s.BS:
            print("matched", j+len(ids), round(time.monotonic()-start, 1), flush=True)
    s.paths.write_once(OUT/"protocol.json", meta)
    s.write_rows(OUT/"items.csv", table)
    s.paths.write_once(OUT/"complete.json", dict(protocol=s.json_hash(meta), items=s.sha(OUT/"items.csv")))
    summarize()


def summarize():
    meta, done = s.read(OUT/"protocol.json"), s.read(OUT/"complete.json")
    if s.json_hash(meta) != done["protocol"] or s.sha(OUT/"items.csv") != done["items"]:
        raise ValueError("Inconsistent direction diagnostics")
    data = s.read_csv(OUT/"items.csv")
    summary = []
    order = None
    for rt in ("pgd", "old"):
        for key in dict.fromkeys(v["method"] for v in data):
            block = [r for r in data if r["route"] == rt and r["method"] == key]
            ids = [r["sample"] for r in block]
            if order is None:
                order = ids
            if len(set(ids)) != 413 or ids != order:
                raise ValueError("Unpaired cases")
            values = {k: round(sum(float(v[k]) for v in block)/len(block), 8)
                      for k in ("gap", "size", "distance", "rmse", "projection", "cosine", "ideal_size", "perpendicular")}
            count = sum(int(v["correct"]) for v in block)
            summary.append(dict(route=rt, method=key, n=len(block), correct=count, **values))
            print(rt, key, count, *(round(x, 4) for x in values.values()), flush=True)
    s.write_rows(OUT/"summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    else:
        main(args)
