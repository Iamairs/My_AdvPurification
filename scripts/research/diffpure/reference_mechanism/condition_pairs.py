"""Paired-noise tests with the same pretrained 100/180 readouts, without choosing a new model."""
import sys
import time

import torch

from common import (DOC, OUT, begin, gpu_memory, json_hash, load, paths, read,
                    read_csv, save, sha, tr, valid, write_rows)
from export_reference import restore
from noise_matrix import data as matrix
from paired_noise import noise_terms
from paired_readouts import draws, paired
from position_fit import variants
from position_features import key, ablation
from replicates import SEEDS, noise_like
from sweep import BS, cohort, results

NAMES = ("krr_123", "mlp_4_2501")


@torch.no_grad()
def main(device):
    spec = begin(device)
    model = paths.classifier(spec, device)
    pur = paths.purifier(spec, device)
    head = paths.classifier(spec, "cpu").backbone.fc
    estimators = {name: restore(spec, name) for name in NAMES}
    features, source = variants(spec)
    test = matrix(spec, source, 100, 180, "test")
    ids, y, images, noise = cohort(spec, "test", device)
    raw = results(spec, "raw", "test")
    assert test["ids"] == ids == raw["ids"] and torch.equal(y, test["y"])
    truth = head(tr.blocks(raw["stats"]["clean"])[3][:, :512])
    meta = dict(parent=json_hash(features), script=sha(__file__), code=sha(ablation.__file__),
                actual=100, condition=180, seeds=list(SEEDS), batch=BS, device=device,
                models={k: json_hash(read(DOC/f"export_{k}.json")) for k in NAMES}, n=len(ids))
    paths.write_once(DOC/"condition_pairs.json", meta)
    prev = {(r["route"], r["sample"], r["estimate"]): r for r in read_csv(DOC/"condition_external_items.csv")
            if r["domain"] == "soc" and r["actual"] == "100" and r["condition"] == "180"}
    ix = draws(y, n=5000)
    scores, stats, details, deltas = [], [], [], []
    start = time.monotonic()
    for rt, x in images.items():
        pos = [test["stats"][rt]]+[load(*key(features, "soc", 100, 180, f"{s}_{rt}")) for s in SEEDS[1:]]
        neg = []
        for seed in SEEDS[:2]:
            path = OUT/"condition_pairs"/f"{rt}_{seed}.pt"
            identity = [json_hash(meta), rt, seed]
            if not valid(path, identity):
                field = noise if seed == SEEDS[0] else noise_like(x, device, seed)
                chunks = []
                for j in range(0, len(x), BS):
                    sl = slice(j, j+BS)
                    image = ablation.estimate(pur.process, pur.noise_model, x[sl].to(device),
                                              -field[sl].to(device), 100, 180)
                    chunks.append(tr.responses(model, image)[0].cpu())
                values = torch.cat(chunks)
                assert torch.isfinite(values).all()
                save(path, values, identity)
            neg.append(load(path, identity))
        for name, predict in estimators.items():
            a, b = [torch.stack([head(predict(v)) for v in group]) for group in (pos, neg)]
            stats.append(dict(route=rt, reader=name, **noise_terms(a, b, truth)))
            options = dict(single=a[0], mean2=a[:2].mean(0), pair2=(a[0]+b[0])/2,
                           mean4=a.mean(0), pair4=(a[:2]+b).mean(0)/2)
            predicted = {k: v.argmax(1) for k, v in options.items()}
            for k in ("single", "mean2", "mean4"):
                assert predicted[k].tolist() == [int(prev[rt, sid, k][name]) for sid in ids]
            for k, p in predicted.items():
                scores.append(dict(route=rt, reader=name, method=k, n=len(y), correct=int((p == y).sum()),
                                   pct=round(100*float((p == y).double().mean()), 4)))
            for m, ref in (("pair2", "mean2"), ("pair4", "mean4"), ("pair2", "single"), ("pair4", "pair2")):
                deltas.append(dict(route=rt, reader=name, method=m, reference=ref,
                                   **paired((predicted[m] == y).numpy(), (predicted[ref] == y).numpy(), ix)))
            columns = {k: p.tolist() for k, p in predicted.items()}
            for i, sid in enumerate(ids):
                details.append(dict(route=rt, reader=name, sample=sid, label=int(y[i]),
                                    **{k: p[i] for k, p in columns.items()}))
            print(rt, name, [r["correct"] for r in scores[-5:]], gpu_memory(device),
                  round(time.monotonic()-start, 1), flush=True)
    for name, table in (("", scores), ("_items", details), ("_stats", stats), ("_deltas", deltas)):
        write_rows(DOC/f"condition_pairs{name}.csv", table)


if __name__ == "__main__":
    main(sys.argv[1])
