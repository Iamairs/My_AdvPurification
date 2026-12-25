"""Controlled masked latent training and ordinary prediction on cached clean features."""
import sys
import time

import torch

from common import (DOC, OUT, atomic_json, begin, cached, json_hash, load, metric,
                    paths, reg, save, sha, train_id, valid, write_rows)
from advpur.research.diffpure.reference_mechanism import embedding as emb

MODES = ("mlp", "masked", "online", "ema", "joint_only")
SEEDS = (2501, 2502, 2503)
EPOCHS = 60


def train(x, clean, target, seed, mode):
    torch.manual_seed(seed)
    net = emb.Regression(x.shape[1], target.shape[1])
    rng = torch.Generator().manual_seed(seed+100)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=5e-5)
    trace = []
    for epoch in range(EPOCHS):
        total = 0.
        for ix in torch.randperm(len(x), generator=rng).split(128):
            loss = net.loss(x[ix], clean[ix], target[ix], mode)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if mode in ("ema", "joint_only"):
                net.update_teacher(.99)
            total += float(loss.detach())*len(ix)
        schedule.step()
        if (epoch+1) % 10 == 0:
            with torch.no_grad():
                z = net.encoder(x)
                trace.append(dict(mode=mode, seed=seed, epoch=epoch+1, loss=total/len(x),
                                  rank=emb.effective_rank(z), std=float(z.std(0).mean())))
    return net.eval(), trace


def main():
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    stats, deep, y, ids, clean = cached(spec)
    raw = reg.flat(stats["train"]["clean"])
    x = emb.standardize(raw, raw)
    clean = reg.flat(clean)
    clean = emb.standardize(clean, clean)
    offset = deep.mean(0)
    scale = (deep-offset).square().mean().sqrt()
    target = (deep-offset)/scale
    meta = dict(train=train_id(spec), epochs=EPOCHS, seeds=list(SEEDS), modes=list(MODES),
                script=sha(__file__), code=sha(emb.__file__), splits={k: json_hash(v) for k, v in ids.items()},
                torch=str(torch.__version__), device="cpu", batch=128, mask=.25, ema=.99, aux=.25)
    paths.write_once(DOC/"embedding.json", meta)
    trace, scores, decisions = [], [], {}
    start = time.monotonic()
    for seed in SEEDS:
        for mode in MODES:
            path = OUT/"embedding"/f"{mode}_{seed}.pt"
            key = [json_hash(meta), mode, seed]
            if not valid(path, key):
                net, history = train(x, clean, target, seed, mode)
                save(path, dict(state=net.state_dict(), trace=history), key)
            run = load(path, key)
            trace.extend(run["trace"])
            net = emb.Regression(x.shape[1]).eval()
            net.load_state_dict(run["state"])
            with torch.no_grad():
                for split in ("val", "test"):
                    for route, v in stats[split].items():
                        q = emb.standardize(raw, reg.flat(v))
                        if mode == "joint_only":
                            enc = torch.nn.functional.normalize(net.encoder(x), dim=-1)
                            query = torch.nn.functional.normalize(net.encoder(q), dim=-1)
                            vector = reg.ridge(enc, deep, query)
                        else:
                            vector = net(q)*scale+offset
                        if not torch.isfinite(vector).all():
                            raise ValueError("Invalid prediction")
                        scores.append(dict(seed=seed, mode=mode, split=split, route=route,
                                           **metric(fc, vector, y[split])))
                        decisions.setdefault((split, route), {})[f"{mode}_{seed}"] = fc(vector).argmax(1)
            write_rows(DOC/"embedding_training.csv", trace)
            write_rows(DOC/"embedding_scores.csv", scores)
            print(seed, mode, round(time.monotonic()-start, 1),
                  [r["correct"] for r in scores[-3:]], flush=True)
    items = [dict(split=s, route=k, sample=sid, label=int(y[s][i]),
                  **{name: int(d[i]) for name, d in ds.items()})
             for (s, k), ds in decisions.items() for i, sid in enumerate(ids[s])]
    write_rows(DOC/"embedding_items.csv", items)


if __name__ == "__main__":
    main()
