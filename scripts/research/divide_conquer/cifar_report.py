"""Rebuild publication tables from completed single-GPU CIFAR results, never from smoke runs."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear.local_preconditioning import protocol as base, evaluate as ev
from advpur.research.divide_conquer import protocol as p, cifar as bench

DST = p.DOC/"results/cifar10"


def read(variant, seed, eager=False):
    cfg = p.settings("cifar10")
    name = f"{variant}_{seed}"+("_eager" if eager else "")
    folder = resolve_path(cfg["output"])/"eval"/name
    meta = base.read_json(folder/"protocol.json")
    inputs, labels, ids = p.cifar_data(cfg)
    x, y = inputs[ids], labels[ids]
    order = bench.batches(len(x), cfg["batch"])
    if (meta["profile"] != "cifar10_author_script_mirrors" or meta["config"] != cfg or
            meta["seed"] != seed or meta["variant"] != variant or
            meta["input_sha256"] != p.digest([x,y,ids]) or
            meta["batches"] != [b.tolist() for b in order]):
        raise ValueError("Filenames, source data or protocol changed")
    collected = {}
    timings = {}
    for i, idx in enumerate(order):
        identity = dict(protocol=json_hash(meta), batch=i, ids=ids[idx].tolist())
        for group in ("pgd","clean","adv"):
            payload = ev.cross.cached(folder/f"b{i:02d}"/(group+".pt"), identity)
            timings[group] = timings.get(group, 0)+payload["seconds"]
            if group == "pgd":
                observed = payload["observed"]
                if (not observed.isfinite().all() or observed.min() < 0 or observed.max() > 1 or
                        (observed-x[idx]).abs().max() > cfg["pgd"]["epsilon"]+1.e-7):
                    raise ValueError("Invalid PGD output")
            else:
                pred, counts = bench.vote(payload["predictions"])
                assert payload["predictions"].shape == (cfg["votes"], len(idx))
                assert torch.equal(pred,payload["voted"]) and torch.equal(counts,payload["counts"])
            for key, z in payload.items():
                if key in ("rng","seconds") or z is None:
                    continue
                if key in ("predictions","rmse","ssim"):
                    z = z.T
                dest = collected.setdefault(group+"_"+key, [])
                dest.append(z)
    restore = torch.cat(order).argsort()
    data = {key:torch.cat(parts)[restore] for key,parts in collected.items()}
    if not eager:
        meta["replay"] = base.read_json(folder/"replay.json")
    meta.update(timings=timings, attack_sha256=p.digest([data["pgd_observed"]]))
    return meta, x, y, ids, data


def summarize(meta, x, y, ids, data):
    rows, images = [], []
    for group in ("clean","adv"):
        direct = data["pgd_"+group+"_pred"]
        pred = data[group+"_voted"]
        counts = data[group+"_counts"]
        ties = (counts == counts.amax(1,keepdim=True)).sum(1) > 1
        paths = data[group+"_predictions"]
        ssim = data[group+"_ssim"].mean(1)
        rmse = data[group+"_rmse"].mean(1)
        mask = data.get(group+"_mask")
        stats = {}
        if mask is not None:
            a, b = mask.bool().flatten(1), data["clean_mask"].bool().flatten(1)
            stats["area"] = a.float().mean(1)
            if group != "clean":
                err = (data["pgd_observed"]-x).square().sum(1).flatten(1)
                stats["iou"] = (a & b).sum(1)/(a | b).sum(1).clamp_min(1)
                stats["energy"] = (err*a).sum(1)/err.sum(1).clamp_min(1e-12)
        shared = dict(variant=meta["variant"], seed=meta["seed"], group=group)
        row = dict(**shared, n=len(y), raw=int((direct==y).sum()), first=int((paths[:,0]==y).sum()),
                   single=float((paths == y[:, None]).double().mean()), vote_correct=int((pred==y).sum()),
                   vote_accuracy=float((pred==y).double().mean()), ties=int(ties.sum()),
                   fixed=int(((direct!=y)&(pred==y)).sum()), broken=int(((direct==y)&(pred!=y)).sum()),
                   rmse=float(rmse.double().mean()), ssim=float(ssim.double().mean()))
        for k in ("area","iou","energy"):
            row[k] = float(stats[k].double().mean()) if k in stats else ""
        rows.append(row)
        for j, sid in enumerate(ids):
            images.append(dict(**shared, index=int(sid), label=int(y[j]), raw=int(direct[j]), voted=int(pred[j]),
                               path_classes="|".join(str(int(c)) for c in paths[j]), rmse=round(float(rmse[j]),5),
                               ssim=round(float(ssim[j]),6)))
    return rows,images


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="dc200")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    meta, x, y, ids, data = read(args.variant, args.seed, args.eager)
    rows, images = summarize(meta, x, y, ids, data)
    dest = DST/f"{args.variant}_{args.seed}"
    atomic_json(dest/"protocol.json", meta)
    base.save_csv(dest/"summary.csv", rows)
    base.save_csv(dest/"per_image.csv", images)
    for row in rows:
        print(row)
