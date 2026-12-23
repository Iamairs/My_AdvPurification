"""Replay a single confidence-weighted image update on the existing paired inputs."""
import os
import sys
import time
from pathlib import Path

import torch

from experiment import (DOC, ROOT, atomic_json, evaluation, file_hash, gpu_memory, init, json_hash,
                        load, paths, read, restore, source, write_rows)
from improve_bank import DEST, OUT, cg, restore_selected, t
from improve_witness import SEED, BATCH, witnesses
from improve_audit import index
from summarize_adaptive import matched, verify_batch
from advpur.research.diffpure import guidance_shrinkage as shrink


def predict(net, x, z):
    out = net.edit(x, z)
    reduced, scale = shrink.shrink_edit(net.bank(x), z, out)
    logits = net.base(out), net.base(reduced)
    if not all(torch.isfinite(v).all() for v in logits) or reduced.min() < 0 or reduced.max() > 1:
        raise ValueError("Invalid reduced image or logits")
    return logits[0], logits[1], scale


@torch.no_grad()
def run(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device, .06)
    start = time.monotonic()
    spec = source()
    data = evaluation(spec)
    banks, choice = restore_selected(spec)
    refs = restore(spec, device)
    pur = paths.purifier(spec, device)
    net = cg.Continuous(refs.base, t.TemplateClassifier(banks[choice]), refs.centroids, pur).to(device).eval()
    ids, views, labels = witnesses(data, choice, banks[choice])
    fixed = index(DEST/"witness_images.csv", ["sample", "route"])
    cross = index(DEST/"cross.csv", ["sample", "origin"])
    details, summary = [], []

    def record(rows, route):
        hits = {k: [r[k] == r["label"] for r in rows] for k in ("continuous", "shrink")}
        summary.append(dict(route=route, original=sum(hits["continuous"]), reduced=sum(hits["shrink"]),
                            **matched(hits["shrink"], hits["continuous"])))
        print(summary[-1], flush=True)

    def evaluate(route, samples, inputs, y, batch, baseline, endpoint=None, protocol=None):
        rows = []
        for j in range(0, len(samples), batch):
            sl = slice(j, j+batch)
            x = inputs[sl].to(device)
            if protocol is None:
                if endpoint is None:
                    torch.manual_seed(SEED+j)
                    z = cg.ddim(pur, x, torch.randn_like(x))
                else:
                    z = endpoint[sl].to(device)
                a, b, weight = predict(net, x, z)
            else:
                torch.manual_seed(protocol["decision"]+j)
                a = b = 0
                for _ in range(protocol["repeats"]):
                    noise = torch.randn_like(x)
                    torch.randn_like(x)
                    u, v, weight = predict(net, x, cg.ddim(pur, x, noise))
                    a, b = a+u, b+v
                a, b = a/protocol["repeats"], b/protocol["repeats"]
            for i, sid in enumerate(samples[sl]):
                ref = baseline[sid, route]
                if int(ref["label"]) != int(y[j+i]) or int(a[i].argmax()) != int(ref["continuous"]):
                    raise ValueError("Unmatched original decision")
                rows.append(dict(sample=sid, route=route, label=int(y[j+i]), weight=float(weight[i]),
                                 continuous=int(a[i].argmax()), shrink=int(b[i].argmax())))
        record(rows, route)
        details.extend(rows)
        return rows

    for route, key in (("clean", "raw"), ("pgd", "raw_pgd"), ("aa", "raw_aa")):
        evaluate(route, data["ids"], data[key], data["y"], 32, fixed, data[route])
    evaluate("witness", ids, views, labels, BATCH, fixed)
    meta = read(DEST/"direct_protocol.json")
    cfg = meta["previous"]
    tag = "direct_det_n20_b4_eot2"
    if cfg != read(DOC/tag/"protocol.json") or cfg["source"] != json_hash(spec):
        raise ValueError("Wrong baseline")
    table = {s: i for i, s in enumerate(data["ids"])}
    cohort = cfg["ids"]
    ix = [table[s] for s in cohort]
    y = data["y"][ix]
    joint = []
    for origin in meta["candidates"]:
        batches = []
        for j in range(0, len(cohort), cfg["batch"]):
            sl = slice(j, j+cfg["batch"])
            if origin == "continuous":
                rec = load(OUT/"direct"/f"{j:03d}.pt", [json_hash(meta), j])
            else:
                rec = load(ROOT/tag/origin/f"{j:03d}.pt", [json_hash(cfg), origin, j])
            verify_batch(rec, data["raw"][ix[sl]], y[sl], cohort[sl], cfg["config"]["epsilon"])
            batches.append(rec["adv"])
        joint.append(evaluate(origin, cohort, torch.cat(batches), y, cfg["batch"], cross, protocol=cfg))
    record([dict(label=1, **{k: int(all(r[k] == r["label"] for r in group))
                            for k in ("continuous", "shrink")}) for group in zip(*joint)], "joint6")
    write_rows(DEST/"shrink.csv", summary)
    write_rows(DEST/"shrink_images.csv", details)
    atomic_json(DEST/"shrink_protocol.json", dict(device=device, source=json_hash(spec), bank=choice,
                seconds=time.monotonic()-start, peak=gpu_memory(device), direct=json_hash(meta),
                witness=read(DEST/"witness_protocol.json"), sources={p.name: file_hash(p)
                for p in (Path(__file__), Path(cg.__file__), Path(shrink.__file__))}))


if __name__ == "__main__":
    run(sys.argv[1])
