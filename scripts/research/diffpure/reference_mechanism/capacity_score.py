"""Evaluate the matched single-noise and multi-noise U-Nets using the same paired clean readout."""
import sys
import time

import torch

from common import (DOC, begin, fetch, gpu_memory, json_hash, load, paths, read, read_csv, reg,
                    ro, save, sha, tr, valid, write_rows)
from paired_readouts import draws, paired
from sweep import BS, cohort, extract, results
import capacity_train as ct
from advpur.research.diffpure.reference_mechanism import ablation

LEVELS = (180, 100)
LAYERS = ("123", "4")


@torch.no_grad()
def main(device, selected):
    seed = int(selected)
    assert seed in ct.SEEDS
    spec = begin(device, .12)
    train = fetch(spec, "train", "clean")
    info = read(DOC/"capacity.json")
    assert info == ct.protocol(spec, device)
    manifest = {r["mode"]: r for r in read_csv(DOC/f"capacity_{seed}_models.csv")}
    for k in ("initial", "order", "first_noise", "final_noise_state"):
        assert manifest["fixed"][k] == manifest["varied"][k]
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    fc = paths.classifier(spec, "cpu").backbone.fc
    cfg = dict(source=json_hash(spec), parent=json_hash(info), models=json_hash(manifest),
               batch=BS, seed=seed, levels=list(LEVELS), layers=list(LAYERS), script=sha(__file__),
               code=sha(ablation.__file__), kernel=sha(ro.__file__), device=device)
    paths.write_once(DOC/f"capacity_{seed}_eval.json", cfg)
    start, root = time.monotonic(), ct.ROOT/"evaluation"
    meta = json_hash(cfg)
    data = {s: cohort(spec, s, device) for s in ("train", "val", "test")}
    assert data["train"][0] == train["ids"]
    # Hardware checks compare the first reference features before any checkpoint is replaced.
    first_x = data["test"][2]["clean"][:BS].to(device)
    first_eps = data["test"][3][:BS].to(device)
    first_z = ablation.estimate(pur.process, pur.noise_model, first_x, first_eps, 180, 180)
    expected = results(spec, "dm_180", "test")["stats"]["clean"][:BS]
    torch.testing.assert_close(tr.responses(net, first_z)[0].cpu(), expected, rtol=1e-5, atol=1e-5)
    scores, items, deltas, all_preds = [], [], [], {}
    for mode in ct.MODES:
        path, identity = ct.checkpoint(info, mode, seed, ct.STEPS)
        saved = load(path, identity)
        assert sha(path) == manifest[mode]["sha256"] and saved["step"] == ct.STEPS
        pur.model.load_state_dict(saved["ema"], strict=True)
        assert ct.fingerprint(pur.model.parameters()) == manifest[mode]["ema"]
        del saved
        for q in LEVELS:
            for split, pack in data.items():
                target = root/f"{mode}_{seed}_{q}_{split}.pt"
                key = [meta, mode, q, split]
                if not valid(target, key):
                    def observe(x, noise):
                        return ablation.estimate(pur.process, pur.noise_model, x, noise, q, 180)
                    features = extract(net, pur, "capacity", pack, device, fn=observe)
                    save(target, features, key)
                tensor = load(target, key)
                ids, y = pack[:2]
                assert ids == tensor["ids"] and torch.equal(y, tensor["y"])
                if split == "train":
                    fits = {l: ro.SemanticReference(reg.select(tensor["stats"]["clean"], l), train["deep"][:, 0])
                            for l in LAYERS}
                    continue
                for rt, v in tensor["stats"].items():
                    x0 = fc(tr.blocks(v)[3][:, :512]).argmax(1)
                    columns = {"direct": x0.tolist()}
                    for l, estimator in fits.items():
                        h = estimator(reg.select(v, l))
                        paired_h = estimator(reg.select(tensor["stats"]["clean"], l))
                        p = fc(h).argmax(1)
                        columns[f"layer_{l}"] = p.tolist()
                        all_preds[mode, q, l, split, rt] = p
                        hits = int((p == y).sum())
                        scores.append(dict(mode=mode, seed=seed, actual=q, condition=180, split=split, route=rt,
                                           layers=l, n=len(y), correct=hits, pct=round(100*hits/len(y), 4),
                                           direct=int((x0 == y).sum()), drift=float((h-paired_h).square().mean()),
                                           rmse=float(tensor["error"][rt].mean()), paired=float(tensor["drift"][rt].mean())))
                    for i, sid in enumerate(ids):
                        items.append(dict(mode=mode, seed=seed, actual=q, condition=180, split=split, route=rt,
                                          sample=sid, label=int(y[i]), **{k: v[i] for k, v in columns.items()}))
                print(seed, mode, q, split, [r["correct"] for r in scores[-2*len(tensor["stats"]):]],
                      round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
    for split in ("val", "test"):
        y = data[split][1]
        ix = draws(y, n=3000)
        for rt in data[split][2]:
            for l in LAYERS:
                for a, b in ((("varied", 180), ("fixed", 180)), (("varied", 100), ("fixed", 100)),
                             (("fixed", 100), ("fixed", 180)), (("varied", 100), ("varied", 180))):
                    va, vb = [all_preds[m, q, l, split, rt] == y for m, q in (a, b)]
                    deltas.append(dict(seed=seed, split=split, route=rt, layers=l, mode=a[0],
                                       actual=a[1], baseline=b[0], base_actual=b[1],
                                       **paired(va.numpy(), vb.numpy(), ix)))
    for k, table in (("scores", scores), ("items", items), ("paired", deltas)):
        write_rows(DOC/f"capacity_{seed}_{k}.csv", table)


if __name__ == "__main__":
    main(*sys.argv[1:])
