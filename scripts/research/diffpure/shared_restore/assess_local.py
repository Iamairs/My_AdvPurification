"""Evaluate the frozen readouts only on the held-out development split."""
import argparse
from collections import defaultdict

import torch

import study as s
import local_observations as data
import reference_masks
import fit_local as fit
import baseline
import collect_shared as collect
from advpur.research.diffpure.shared_restore import structure

DEST = s.DOC/"development"


def summarize(records, dest):
    groups = defaultdict(list)
    for row in records:
        groups[row["route"], row["method"]].append(row)
    result = []
    first = None
    for (rt, method), group in groups.items():
        ids = [(r["sample"], r["label"]) for r in group]
        if first is None:
            first = ids
        if not (ids == first and len(ids) == len(set(ids)) == 413):
            raise ValueError("Unpaired development outputs")
        measures = {k: round(sum(r[k] for r in group)/413, 7) for k in group[0]
                    if k not in ("sample", "label", "method", "route", "res", "ref")}
        correct = sum(r["label"] == r["res"] for r in group)
        result.append(dict(route=rt, method=method, n=413, correct=correct, pct=round(100*correct/413, 6), **measures))
        print(rt, method, correct, *(round(measures[k], 4) for k in ("ssim", "rmse", "stable_rmse", "contrast_rmse")))
    s.write_rows(dest/"scores.csv", result)
    s.write_rows(dest/"items.csv", records)


def measure(net, route, images, x, ref, y, ids, clean, masks):
    pred = net.backbone.fc(ref).argmax(1).tolist()
    for name, image in images:
        statistics = baseline.packed_metrics({"res": net}, image, y, clean, x, masks)
        for i, sid in enumerate(ids):
            yield dict(sample=sid, label=int(y[i]), route=route, method=name, ref=pred[i],
                       **{k: row[i] for k, row in statistics.items()})


def split(device, spec, meta):
    ids, y, views, field = s.cohort(spec, "val", device)
    support = reference_masks.get(spec, "val", ids)
    shared = collect.metadata("val")
    if meta["ids"] != s.json_hash(ids) or meta["field"] != s.ct.fingerprint([field]):
        raise ValueError("New development split")
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        target, clean = y[sl].to(device), views["clean"][sl].to(device)
        area = support[sl].to(device)
        masks = area, structure.masks(clean, area)
        original = collect.batch(shared, j)
        observations = data.batch(meta, j)
        if ids[sl] != observations["ids"] or ids[sl] != original["ids"]:
            raise ValueError("Mismatched local examples")
        for rt in s.DEV:
            inputs = observations["samples"][rt]
            if not torch.equal(inputs["x"], views[rt][sl]):
                raise ValueError("Different query")
            batch = {k: v.to(device) for k, v in original["records"][rt].items()}
            yield (j, rt, inputs["x"].to(device), inputs["cues"].to(device), batch, field[sl].to(device),
                   target, ids[sl], clean, masks)


@torch.no_grad()
def main(args):
    device = args.device
    spec = s.setup(device)
    model, identity = s.model(spec, device)
    meta = data.metadata("val")
    nets, hashes = {}, {}
    for mode in args.modes:
        key = fit.tag(args.recipe, mode, args.seed, not args.pixel)
        nets[key], hashes[key] = fit.restored(key, device, identity)
    dest = DEST/fit.tag(args.recipe, "group", args.seed, not args.pixel)
    info = dict(inputs=s.json_hash(meta), readers=hashes, source=s.sha(__file__),
                metrics=s.signatures(baseline.__file__, structure.__file__))
    s.paths.write_once(dest/"protocol.json", info)
    output = []
    for j, rt, x, f, shared, eps, y, ids, clean, masks in split(device, spec, meta):
        ref = (shared["vplus"]+shared["vminus"])*.5
        images = []
        for key, net in nets.items():
            z = net(x, f)
            if float((z-x).abs().max()) > 8/255+2e-6:
                raise ValueError("Incorrect output radius")
            if j == 0:
                torch.testing.assert_close(z, fit.local.LocalRestore(model, net)(x, eps), atol=0, rtol=0)
            images.append((key, z))
        output.extend(measure(model.classifier, rt, images, x, ref, y, ids, clean, masks))
    summarize(output, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("--modes", nargs="+", choices=fit.MODES, default=fit.MODES)
    p.add_argument("--recipe", choices=fit.RECIPES, default="mixed")
    p.add_argument("--seed", type=int, default=fit.SEED)
    p.add_argument("--pixel", action="store_true")
    main(p.parse_args())
