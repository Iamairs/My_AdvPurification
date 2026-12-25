"""Monte Carlo first estimates, independent of the number of DDIM reverse steps."""
import sys
import time

import torch

from common import (DOC, OUT, begin, fetch, gpu_memory, json_hash, load, paths, read,
                    read_csv, reg, ro, save, sha, tr, valid, write_rows)
from paired_readouts import draws, paired
from sweep import BS, cohort, filters, results

SEEDS = (772, 1772, 2772, 3772)
LEVELS = (180, 220)
ROOT = OUT/"replicates"


def noise_like(images, device, seed):
    rng = torch.Generator(device=device).manual_seed(seed)
    return torch.cat([torch.randn(x.shape, device=device, generator=rng).cpu() for x in images.split(10)])


def key(meta, level, seed, route):
    return ROOT/f"{level}_{seed}_{route}.pt", [json_hash(meta), level, seed, route]


@torch.no_grad()
def generate(device):
    spec = begin(device)
    ids, y, inputs, eps = cohort(spec, "test", device)
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    meta = dict(source=json_hash(spec), stages=list(LEVELS), seeds=list(SEEDS), ids=json_hash(ids), batch=BS,
                eps_batch=10, script=sha(__file__), code=sha(filters.__file__), trajectory=sha(tr.__file__),
                sweep=json_hash(read(DOC/"sweep_test.json")), torch=str(torch.__version__), device=device)
    paths.write_once(DOC/"replicates.json", meta)
    start = time.monotonic()
    for seed in SEEDS:
        noise = noise_like(inputs["clean"], device, seed)
        if seed == SEEDS[0]:
            torch.testing.assert_close(eps, noise, atol=0, rtol=0)
            continue
        for level in LEVELS:
            for route, batch in inputs.items():
                path, identity = key(meta, level, seed, route)
                if valid(path, identity):
                    continue
                features = []
                for j in range(0, len(y), BS):
                    sl = slice(j, j+BS)
                    x = batch[sl].to(device)
                    z = filters.transform(f"dm_{level}", pur, x, noise[sl].to(device))
                    a, _ = tr.responses(net, z)
                    features.append(a.cpu())
                value = torch.cat(features)
                assert torch.isfinite(value).all()
                save(path, value, identity)
                print(level, route, seed, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)


@torch.no_grad()
def score():
    spec = begin()
    meta = read(DOC/"replicates.json")
    assert meta["source"] == json_hash(spec) and meta["script"] == sha(__file__)
    assert meta["trajectory"] == sha(tr.__file__) and meta["code"] == sha(filters.__file__)
    teacher = fetch(spec, "train", "clean")
    fc = paths.classifier(spec, "cpu").backbone.fc
    old = {(r["method"], r["route"], r["sample"]): r for r in read_csv(DOC/"layers_items.csv")}
    rows, items, deltas, variations = [], [], [], []
    for level in LEVELS:
        method = f"dm_{level}"
        train, test = [results(spec, method, s) for s in ("train", "test")]
        assert train["ids"] == teacher["ids"] and json_hash(test["ids"]) == meta["ids"]
        y = test["y"]
        ix = draws(y, n=3000)
        fits = {k: ro.SemanticReference(reg.select(train["stats"]["clean"], k), teacher["deep"][:, 0])
                for k in ("123", "4", "1234")}
        for route, initial in test["stats"].items():
            stats = [initial]+[load(*key(meta, level, seed, route)) for seed in SEEDS[1:]]
            result = {}
            for layers, fit in fits.items():
                logits = torch.stack([fc(fit(reg.select(v, layers))) for v in stats])
                pred = logits.argmax(2)
                assert [int(old[method, route, s][f"layer_{layers}"]) for s in test["ids"]] == pred[0].tolist()
                candidates = {str(seed): pred[i] for i, seed in enumerate(SEEDS)}
                candidates.update({f"mean{n}": logits[:n].mean(0).argmax(1) for n in (2, 3, 4)})
                for name, classes in candidates.items():
                    result[f"L{layers}_{name}"] = classes
                    rows.append(dict(level=level, route=route, layers=layers, method=name,
                                     n=len(y), correct=int((classes == y).sum()),
                                     pct=round(100*float((classes == y).double().mean()), 4)))
                agree = (pred == pred[:1]).all(0)
                hit = pred == y
                rates = 100*hit.double().mean(1)
                variations.append(dict(level=level, route=route, layers=layers, n=len(y),
                                       same=int(agree.sum()), unanimous_wrong=int((agree & ~hit[0]).sum()),
                                       all_correct=int(hit.all(0).sum()), never_correct=int((~hit).all(0).sum()),
                                       mean=round(float(rates.mean()), 4), sd=round(float(rates.std()), 4)))
            for primary, other in (("L123_mean4", "L123_772"), ("L123_mean2", "L123_772"),
                                   ("L123_mean4", "L123_mean2"), ("L123_mean4", "L4_mean4"),
                                   ("L1234_mean4", "L4_mean4")):
                deltas.append(dict(level=level, route=route, primary=primary, reference=other,
                                   **paired((result[primary] == y).numpy(), (result[other] == y).numpy(), ix)))
            columns = {k: v.tolist() for k, v in result.items()}
            for i, sid in enumerate(test["ids"]):
                items.append(dict(level=level, route=route, sample=sid, label=int(y[i]),
                                  **{k: v[i] for k, v in columns.items()}))
            print(level, route, [r["pct"] for r in rows[-21:-14]], flush=True)
    write_rows(DOC/"replicates.csv", rows)
    write_rows(DOC/"replicates_items.csv", items)
    write_rows(DOC/"replicates_paired.csv", deltas)
    write_rows(DOC/"replicates_variation.csv", variations)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score()
    else:
        generate(sys.argv[1])
