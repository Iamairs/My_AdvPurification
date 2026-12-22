"""Repeat fixed-cache evaluation under precisely the EOT audit's decision rule."""
import argparse
from pathlib import Path

import numpy as np
import torch

from collect_transport_full import DEFAULT, atomic_json, file_hash, json_hash, observe, read, resolve_path
from fit_transport_full import estimate, features
from report_transport_full import DOCS, contrast, write
from score_transport_full import up
from transfer_transport_full import setup


@torch.no_grad()
def collect(out, run, device):
    spec, ds, indices, pur, clf, models = setup(out, device)
    protocol = read(run / "protocol.json")
    source = read(out / "transfer/protocol.json")
    if (protocol["source"] != json_hash(spec) or source["source"] != json_hash(spec)
            or source["models"] != protocol["models"] or protocol["models"] != read(out / "models/training.json")
            or source["ids"][:len(protocol["ids"])] != protocol["ids"] or protocol["batch"] != 5):
        raise ValueError("EOT and transfer inputs disagree")
    records = []
    for j in range(0, len(protocol["ids"]), 5):
        path = out / "transfer" / f"{j//10*10:04d}.pt"
        if read(path.with_suffix(".json")) != [json_hash(source), file_hash(path)]:
            raise ValueError("Expected archived inputs")
        batch = torch.load(path, weights_only=True, map_location="cpu")
        part = slice(j%10, j%10+5)
        ids = list(batch["ids"][part])
        if ids != protocol["ids"][j:j+5]:
            raise ValueError("Mismatched identities")
        for route in ("clean", "res8_pgd", "res8_autoattack"):
            x = batch["views"][route]["x"][part].to(device)
            sums = {}
            torch.manual_seed(protocol["evaluation_seed"]+j)
            for _ in range(protocol["logit_repeats"]):
                result = observe(pur, x, torch.randn_like(x), torch.randn_like(x))
                z, q = [result[k].to(device) for k in ("z", "q")]
                f = features(x)
                pred = estimate(models, "predict", f, q, 6101)
                full = estimate(models, "full", f, q)
                outputs = dict(ddim=z, residual=(z+up((pred[:, -1:]-q[:, -1:])/255)).clamp(0, 1),
                               full=(z+up(full)).clamp(0, 1))
                for kind, value in outputs.items():
                    logits = clf(value)
                    if not torch.isfinite(logits).all():
                        raise ValueError("Invalid logits")
                    sums[kind] = sums.get(kind, 0) + logits
            for kind, total in sums.items():
                predictions = (total / protocol["logit_repeats"]).argmax(1).tolist()
                for sid, label, prediction in zip(ids, batch["labels"][part].tolist(), predictions):
                    records.append(dict(sample=sid, label=label, route=route,
                                        method=kind, prediction=prediction))
        print(j+5, torch.cuda.max_memory_reserved(device)/2**20)
    atomic_json(run / "matched.json", dict(records=records, protocol=json_hash(protocol),
                source=json_hash(source), code=file_hash(Path(__file__))))


def compare(out, run, dest):
    spec = read(run / "protocol.json")
    fixed = read(run / "matched.json")
    if (fixed["protocol"] != json_hash(spec) or fixed["source"] != json_hash(read(out / "transfer/protocol.json"))
            or not (run / "complete.json").exists()):
        raise ValueError("Missing paired evaluation")
    per_image, summary = [], []
    for kind in ("ddim", "full", "residual"):
        rows = [r for r in fixed["records"] if r["method"] == kind]
        lookup = {(r["sample"], r["route"]): r["prediction"] for r in rows}
        if len(lookup) != len(rows) or len(rows) != 3*len(spec["ids"]):
            raise ValueError("Missing matched predictions")
        paired = []
        for j in range(0, len(spec["ids"]), 5):
            result = read(run / f"{kind}_{j:03d}.json")
            for i, sid in enumerate(result["ids"]):
                if result["predictions"]["clean"][i] != lookup[sid, "clean"]:
                    raise ValueError("Clean prediction differs under the same draws")
                paired.append(dict(sample=sid, method=kind, label=result["labels"][i],
                                   clean=lookup[sid, "clean"], pgd=lookup[sid, "res8_pgd"],
                                   autoattack=lookup[sid, "res8_autoattack"],
                                   adaptive=result["predictions"]["adaptive"][i]))
        if [r["sample"] for r in paired] != spec["ids"]:
            raise ValueError("Unexpected sample order")
        hit = {k: np.array([r[k] == r["label"] for r in paired])
               for k in ("clean", "pgd", "autoattack", "adaptive")}
        for route, values in hit.items():
            row = contrast("matched", route, kind, "fixed_pgd", values, hit["pgd"])
            summary.append(row)
            print(kind, route, row["correct"], row["n"])
        per_image.extend(paired)
    dest.mkdir(exist_ok=True, parents=True)
    write(dest / "matched.csv", per_image)
    write(dest / "matched_summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device")
    parser.add_argument("--output", default=DEFAULT)
    parser.add_argument("--dest", default=DOCS)
    parser.add_argument("--run", default="eot2_n30_b5")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    out = resolve_path(args.output)
    run = out / args.run
    if args.compare:
        compare(out, run, resolve_path(args.dest))
    else:
        torch.set_num_threads(3)
        torch.cuda.set_device(args.device)
        torch.cuda.set_per_process_memory_fraction(.035, args.device)
        collect(out, run, args.device)
