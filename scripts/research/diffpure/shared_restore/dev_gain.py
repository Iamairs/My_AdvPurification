"""Assess how much an integrated network leaves uncorrected before fitting any new weights."""
import argparse
import time

import torch

import study as s
import train_joint as train
import assess_joint as assess
import diagnostics as val
from advpur.research.diffpure.shared_restore import bias, calibration, guided, joint

DEST = s.DOC/"dev_gain"
ROOT = s.ROOT/"dev_gain"


def grid():
    yield "raw_output", {}
    for k in (1.25, 1.5, 2., 2.5, 3.):
        yield f"all_{k:g}", dict(size=5, dc=k, gain=k, detail=k)
    for k, slow, fast in ((5, 2, 1.5), (5, 2, 2), (5, 3, 2), (5, 3, 3),
                          (9, 2, 1.5), (9, 3, 2), (5, 2, 1), (5, 1, 2)):
        yield f"safe{k}_{slow}_{fast:g}", dict(size=k, dc=slow, gain=slow, detail=fast, protect=1.)


def variants(x, z):
    return {name: bias.expand(x, z, **params) if params else z for name, params in grid()}


@torch.no_grad()
def main(spec, mode, recipe, seed, device):
    base = train.name(mode, recipe, seed)
    model, identity = train.load_net(spec, base, device)
    test, old = val.previous(spec, device)
    res = s.paths.classifier(spec, device)
    inputs = val.metadata()
    samples, src = val.data.paired(spec, "val")
    field = val.data.noise(samples, "val", device)
    if s.ct.fingerprint([field]) != val.data.metadata("val")["field"]:
        raise ValueError("Invalid random tensor")
    saved = assess.DEST/base/str(train.STEPS)
    earlier = s.read(saved/"protocol.json")
    if earlier["checkpoint"] != identity or earlier["inputs"] != s.json_hash(inputs):
        raise ValueError("Unexpected validation source")
    info = dict(inputs=earlier, scopes=dict(grid()), code=s.signatures(
        __file__, val.__file__, bias.__file__, calibration.__file__, joint.__file__, guided.__file__))
    dest = DEST/base
    s.paths.write_once(dest/"protocol.json", info)
    output, start = [], time.monotonic()
    for j, rt, d, ids, y, clean, masks in val.groups(inputs, spec, device):
        path, key = ROOT/base/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, key):
            x = d["x"]
            z = model(x, field[j:j+s.BS].to(device))
            variants_out = variants(x, z)
            if max(float((v-x).abs().max()) for v in variants_out.values()) > 8/255+2e-6:
                raise ValueError("Excessive displacement")
            rows = list(val.measure(dict(res=res, other=test), rt, variants_out.items(), x, y, ids, clean, masks))
            s.save(path, rows, key)
        output.extend(s.load(path, key))
        if rt == "old" and j % 200 == 0:
            print(mode, j, round(time.monotonic()-start, 1), flush=True)
    ref = {(r["route"], r["sample"]): r for r in s.read_csv(saved/"items.csv")
           if r["method"] == ("pair" if model.feedback else "low")}
    base_rows = [v for v in output if v["method"] == "raw_output"]
    for row in base_rows:
        prior = ref[row["route"], row["sample"]]
        for k in ("res", "other", "rmse", "ssim", "stable_rmse"):
            if float(row[k]) != float(prior[k]):
                raise ValueError(f"Different integrated results for {k}")
    if len(ref) != len(base_rows) or len(ref) != 3*413:
        raise ValueError("Invalid validation alignment")
    val.summary(output, dest)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), n=len(output), replay=len(ref)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("--modes", nargs="+", choices=train.RECIPES, default=train.RECIPES)
    p.add_argument("--recipe", choices=train.VIEWS, default="mixed")
    p.add_argument("--seed", type=int, default=train.SEED)
    args = p.parse_args()
    settings = s.setup(args.device)
    for m in args.modes:
        main(settings, m, args.recipe, args.seed, args.device)
