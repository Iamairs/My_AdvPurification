"""Evaluate alternate references on fixed views and stored counterexamples, without refitting."""
import csv
import os
import sys
import time
from pathlib import Path

import torch

from experiment import (atomic_json, evaluation, file_hash, gpu_memory, init, json_hash, load,
                        paths, read, restore, source, write_rows)
from improve_bank import DEST, OUT, cg, restore_selected, t
from template_verify import SIZE, box, check_data
from summarize_adaptive import matched

SEED = 291223
BATCH = 16


def witnesses(data, choice, weights):
    record = load(OUT / "verification/test" / f"{choice}.pt",
                  [choice, "test", json_hash(data["ids"])])
    if [r["sample"] for r in record["rows"]] != data["ids"]:
        raise ValueError("Reordered verification samples")
    check_data(record, data["raw"], data["y"], weights)
    ids = record["indices"]
    chips = data["raw"][ids].clone()
    c = (chips.shape[2] - SIZE) // 2
    chips[:, :, c:c+SIZE, c:c+SIZE] = record["points"].reshape(-1, 1, SIZE, SIZE) / (255 * box.MIX)
    if (t.TemplateClassifier(weights)(data["raw"][ids]).argmax(1) != data["y"][ids]).any():
        raise ValueError("Expected clean-correct samples only")
    return [data["ids"][i] for i in ids], chips, data["y"][ids]


@torch.no_grad()
def run(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    init(device, .06)
    start = time.monotonic()
    spec = source()
    data = evaluation(spec)
    banks, choice = restore_selected(spec)
    ids, views, labels = witnesses(data, choice, banks[choice])
    print("Validated", len(ids), "witnesses", flush=True)
    if device == "cpu":
        return
    with (DEST / "fixed_images.csv").open(encoding="utf-8") as stream:
        fixed = {(r["sample"], r["route"]): r for r in csv.DictReader(stream)}
    refs = restore(spec, device)
    bank = t.TemplateClassifier(banks[choice]).to(device)
    model = cg.Continuous(refs.base, bank, refs.centroids).eval()
    pur = paths.purifier(spec, device)
    rows, summary = [], []
    for route, key in (("clean", "raw"), ("pgd", "raw_pgd"), ("aa", "raw_aa"), ("witness", None)):
        samples, x, y = (data["ids"], data[key], data["y"]) if key else (ids, views, labels)
        pack = []
        batch = 32 if key else BATCH
        for j in range(0, len(samples), batch):
            sl = slice(j, j+batch)
            image = x[sl].to(device)
            if key:
                z = data[route][sl].to(device)
            else:
                torch.manual_seed(SEED+j)
                z = cg.ddim(pur, image, torch.randn_like(image))
            # The noisy observation and DDIM endpoint share the [0,1] intensity scale.
            mixed = (2 * image + z) / 3
            logits = dict(selected=bank(image), ddim=refs.base(z),
                          continuous=refs.base(model.edit(image, z)), mixed_bank=bank(mixed),
                          mixed_guidance=refs.base(model.edit(mixed, z)))
            if any(not torch.isfinite(v).all() for v in logits.values()):
                raise ValueError("Nonfinite predictions")
            pred = {k: v.argmax(1).tolist() for k, v in logits.items()}
            for i, sid in enumerate(samples[sl]):
                row = dict(sample=sid, route=route, label=int(y[j+i]), **{k: v[i] for k, v in pred.items()})
                if key:
                    baseline = fixed[sid, route]
                    if (any(row[k] != int(baseline[k]) for k in ("label", "selected", "ddim"))
                            or row["continuous"] != int(baseline["selected_new"])):
                        raise ValueError("Fixed reference replay mismatch")
                elif row["selected"] == row["label"]:
                    raise ValueError("Witness failed on GPU")
                pack.append(row)
        rows.extend(pack)
        hits = {k: [r[k] == r["label"] for r in pack] for k in pred}
        for name in hits:
            for ref in ("ddim", "continuous", "mixed_bank"):
                summary.append(dict(route=route, method=name, ref=ref, correct=sum(hits[name]),
                                    **matched(hits[name], hits[ref])))
        print(route, {k: sum(v) for k, v in hits.items()}, gpu_memory(device), flush=True)
    write_rows(DEST / "witness.csv", summary)
    write_rows(DEST / "witness_images.csv", rows)
    atomic_json(DEST / "witness_protocol.json", dict(device=device, seed=SEED, batch=BATCH, fixed_batch=32, draws=1,
                deterministic=True, source=json_hash(spec), bank=read(DEST/"selection.json")["hash"],
                file=file_hash(Path(__file__)), inputs=file_hash(OUT/"verification/test"/f"{choice}.pt"),
                seconds=time.monotonic()-start, peak=gpu_memory(device)))


if __name__ == "__main__":
    run(sys.argv[1])
