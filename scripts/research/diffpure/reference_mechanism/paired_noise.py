"""Do opposite Gaussian draws help at fixed numbers of first-step denoiser calls?"""
import sys
import time

import torch

from common import (DOC, OUT, begin, fetch, gpu_memory, json_hash, load, paths, read,
                    read_csv, reg, ro, save, sha, tr, valid, write_rows)
from paired_readouts import draws, paired
import replicates as rp
from sweep import BS, cohort, filters, results
from advpur.research.diffpure.reference_mechanism.decision import centered

ROOT = OUT/"paired_noise"


def noise_terms(positive, negative, truth):
    """Difference the two independent pairs within image to remove the image-specific mean."""
    a, b = [centered(v[0]-v[1]) for v in (positive, negative)]
    def correlation(x, y):
        return float((x*y).sum()/(x.norm()*y.norm()).clamp_min(1e-12))
    err = lambda v: float(centered(v-truth).square().mean())
    return dict(corr=correlation(a, b), single_var=float((a.square()+b.square()).mean()/4),
                pair_var=float((a+b).square().mean()/8), single_mse=err(positive[0]),
                indep2_mse=err(positive[:2].mean(0)), pair2_mse=err((positive[0]+negative[0])/2),
                indep4_mse=err(positive.mean(0)), pair4_mse=err((positive[:2]+negative).mean(0)/2))


@torch.no_grad()
def main(device):
    spec = begin(device)
    ids, y, inputs, eps = cohort(spec, "test", device)
    train = fetch(spec, "train", "clean")
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    fc = paths.classifier(spec, "cpu").backbone.fc
    prior = read(DOC/"replicates.json")
    assert prior["source"] == json_hash(spec) and prior["script"] == sha(rp.__file__)
    assert prior["ids"] == json_hash(ids) and prior["seeds"] == list(rp.SEEDS)
    meta = dict(parent=json_hash(prior), negative_seeds=prior["seeds"][:2], script=sha(__file__),
                reference=sha(ro.__file__), eps_batch=10, bs=BS, device=device, torch=str(torch.__version__))
    paths.write_once(DOC/"paired_noise.json", meta)
    start = time.monotonic()
    raw = results(spec, "raw", "test")
    truth = fc(tr.blocks(raw["stats"]["clean"])[3][:, :512])
    ix = draws(y, n=3000)
    old = {(int(r["level"]), r["route"], r["sample"]): r for r in read_csv(DOC/"replicates_items.csv")}
    scores, items, deltas, noise = [], [], [], []
    for level in rp.LEVELS:
        training, first = [results(spec, f"dm_{level}", split) for split in ("train", "test")]
        assert training["ids"] == train["ids"] and first["ids"] == ids == raw["ids"]
        fit = ro.SemanticReference(reg.select(training["stats"]["clean"]), train["deep"][:, 0])
        def logits(stats):
            return fc(fit(reg.select(stats)))
        for route, batch in inputs.items():
            pos = [logits(first["stats"][route])]
            pos.extend(logits(load(*rp.key(prior, level, seed, route))) for seed in rp.SEEDS[1:])
            positive = torch.stack(pos)
            neg = []
            for seed in meta["negative_seeds"]:
                path, identity = ROOT/f"{level}_{route}_{seed}.pt", [json_hash(meta), level, route, seed]
                if not valid(path, identity):
                    field = eps if seed == rp.SEEDS[0] else rp.noise_like(batch, device, seed)
                    chunks = []
                    for j in range(0, len(y), BS):
                        sl = slice(j, j+BS)
                        x = batch[sl].to(device)
                        z = filters.transform(f"dm_{level}", pur, x, -field[sl].to(device))
                        chunks.append(tr.responses(net, z)[0].cpu())
                    value = logits(torch.cat(chunks))
                    assert torch.isfinite(value).all()
                    save(path, value, identity)
                neg.append(load(path, identity))
            negative = torch.stack(neg)
            noise.append(dict(level=level, route=route, **noise_terms(positive, negative, truth)))
            candidate = dict(single=positive[0], indep2=positive[:2].mean(0), pair2=(positive[0]+negative[0])/2,
                             indep4=positive.mean(0), pair4=(positive[:2]+negative).mean(0)/2)
            predicted = {k: v.argmax(1) for k, v in candidate.items()}
            for k, col in (("single", "L123_772"), ("indep2", "L123_mean2"), ("indep4", "L123_mean4")):
                assert predicted[k].tolist() == [int(old[level, route, sid][col]) for sid in ids]
            for k, v in predicted.items():
                scores.append(dict(level=level, route=route, method=k, n=len(y), correct=int((v == y).sum()),
                                   pct=round(100*float((v == y).double().mean()), 4)))
            for a, b in (("pair2", "indep2"), ("pair4", "indep4"), ("pair4", "pair2"), ("pair4", "single")):
                deltas.append(dict(level=level, route=route, method=a, reference=b,
                                   **paired((predicted[a] == y).numpy(), (predicted[b] == y).numpy(), ix)))
            for j, sid in enumerate(ids):
                items.append(dict(level=level, route=route, sample=sid, label=int(y[j]),
                                  **{k: int(v[j]) for k, v in predicted.items()}))
            print(level, route, [r["correct"] for r in scores[-5:]], gpu_memory(device),
                  round(time.monotonic()-start, 1), flush=True)
    write_rows(DOC/"paired_noise.csv", scores)
    write_rows(DOC/"paired_noise_deltas.csv", deltas)
    write_rows(DOC/"paired_noise_stats.csv", noise)
    write_rows(DOC/"paired_noise_items.csv", items)


if __name__ == "__main__":
    main(sys.argv[1])
