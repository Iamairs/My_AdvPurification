"""Paired one-pass residual baselines, with fixed vs varying Gaussian training strengths."""
import sys
import time

import torch
from torch.nn import functional as F

from common import (DOC, OUT, begin, dev_data, fetch, gpu_memory, json_hash, load, metric,
                    paths, reg, ro, save, sha, tr, valid, write_rows)
from sweep import BS, cohort, extract, filters, results
from advpur.research.diffpure.reference_mechanism import ablation

SEEDS = (42025, 42026, 42027)
MODES = ("fixed", "varied")
EPOCHS = 24
ROOT = OUT/"noise_training"


def fit(clean, model, alpha, mode, seed, device, meta):
    folder = ROOT/f"{mode}_{seed}"
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS, eta_min=5e-5)
    trace = []
    for epoch in range(EPOCHS):
        path, key = folder/f"{epoch:02d}.pt", [json_hash(meta), mode, seed, epoch]
        if valid(path, key):
            ckpt = load(path, key)
            model.load_state_dict(ckpt["model"])
            optim.load_state_dict(ckpt["optimizer"])
            sched.load_state_dict(ckpt["scheduler"])
            trace.append(ckpt["row"])
            continue
        model.train()
        order = torch.randperm(len(clean), generator=torch.Generator().manual_seed(seed+epoch))
        rng = torch.Generator(device=device).manual_seed(seed+100*epoch)
        time_rng = torch.Generator(device=device).manual_seed(seed+200000+100*epoch)
        total = 0.
        for ix in order.split(BS):
            x = clean[ix].to(device)
            eps = torch.randn(x.shape, device=device, generator=rng)
            if mode == "fixed":
                t = torch.full((len(ix),), 179, dtype=torch.long, device=device)
            else:
                t = torch.randint(len(alpha), (len(ix),), generator=time_rng, device=device)
            a = alpha[t, None, None, None]
            sigma = (1-a).sqrt()
            state = a.sqrt()*(2*x-1)+sigma*eps
            loss = F.mse_loss(model(state, sigma), eps)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += float(loss.detach())*len(ix)
        sched.step()
        if not 0 < total < 10*len(clean):
            raise ValueError(f"Unstable loss {total}")
        row = dict(seed=seed, mode=mode, epoch=epoch+1, loss=total/len(clean))
        trace.append(row)
        save(path, dict(model=model.state_dict(), optimizer=optim.state_dict(), scheduler=sched.state_dict(),
                        row=row), key)
        if (epoch+1) % 8 == 0:
            print(row, gpu_memory(device), flush=True)
    return model.eval().requires_grad_(False), trace


@torch.no_grad()
def score(spec, net, fc, process, model, alpha, mode, seed, device, meta, train):
    rows, items = [], []
    def transform(x, eps):
        state = filters.corrupt(process, x, eps, 180)[0]
        return model.clean(state, alpha[179].reshape(1, 1, 1, 1))

    for split in ("train", "val", "test"):
        path = ROOT/f"{mode}_{seed}"/f"{split}.pt"
        key = [json_hash(meta), mode, seed, split]
        if not valid(path, key):
            obs = extract(net, None, "control", cohort(spec, split, device), device, fn=transform)
            save(path, obs, key)
        obs = load(path, key)
        if split == "train":
            assert obs["ids"] == train["ids"]
            head = ro.SemanticReference(reg.select(obs["stats"]["clean"]), train["deep"][:, 0])
            continue
        raw = results(spec, "raw", split)
        assert raw["ids"] == obs["ids"] and torch.equal(raw["y"], obs["y"])
        teacher = tr.blocks(raw["stats"]["clean"])[3][:, :512]
        clean = head(reg.select(obs["stats"]["clean"]))
        for rt, v in obs["stats"].items():
            estimate = head(reg.select(v))
            direct = fc(tr.blocks(v)[3][:, :512]).argmax(1)
            rows.append(dict(mode=mode, seed=seed, split=split, route=rt,
                             **metric(fc, estimate, obs["y"], teacher),
                             direct=int((direct == obs["y"]).sum()),
                             bias=float((clean-teacher).square().mean()),
                             drift=float((estimate-clean).square().mean()),
                             rmse=float(obs["error"][rt].mean()), paired=float(obs["drift"][rt].mean())))
            pred = fc(estimate).argmax(1)
            for i, sid in enumerate(obs["ids"]):
                items.append(dict(mode=mode, seed=seed, split=split, route=rt, sample=sid, label=int(obs["y"][i]),
                                  joint=int(pred[i]), direct=int(direct[i])))
    return rows, items


def main(device):
    start = time.monotonic()
    spec = begin(device)
    clean = dev_data(spec, "train")
    train = fetch(spec, "train", "clean")
    assert clean["ids"] == train["ids"]
    process = paths.purifier(spec, "cpu").process
    net = paths.classifier(spec, device)
    fc = paths.classifier(spec, "cpu").backbone.fc
    alpha = torch.as_tensor(process.alphas_cumprod, device=device, dtype=torch.float32)
    assert len(alpha) == 1000
    count = sum(p.numel() for p in ablation.NoiseEstimator().parameters())
    meta = dict(source=json_hash(spec), train=json_hash(train["ids"]), batch=BS, seeds=list(SEEDS),
                modes=list(MODES), epochs=EPOCHS, parameters=count, torch=str(torch.__version__), device=device,
                code=sha(ablation.__file__), base=sha(ablation.denoiser.__file__), script=sha(__file__),
                steps=len(alpha), level=180, target="epsilon", lr=.001, end_lr=.00005, decay=.0001)
    paths.write_once(DOC/"noise_training.json", meta)
    trace, scores, decisions = [], [], []
    for seed in SEEDS:
        for mode in MODES:
            torch.manual_seed(seed)
            model = ablation.NoiseEstimator().to(device)
            model, history = fit(clean["raw"], model, alpha, mode, seed, device, meta)
            rows, items = score(spec, net, fc, process, model, alpha, mode, seed, device, meta, train)
            trace.extend(history)
            scores.extend(rows)
            decisions.extend(items)
            print(seed, mode, [r["correct"] for r in rows], round(time.monotonic()-start, 1), flush=True)
            write_rows(DOC/"noise_training_trace.csv", trace)
            write_rows(DOC/"noise_training_scores.csv", scores)
    write_rows(DOC/"noise_training_items.csv", decisions)
    summary = []
    for mode in MODES:
        for split, route in dict.fromkeys((r["split"], r["route"]) for r in scores):
            selected = [r for r in scores if (r["mode"], r["split"], r["route"]) == (mode, split, route)]
            assert len(selected) == 3
            row = dict(mode=mode, split=split, route=route, seeds=3, n=selected[0]["n"])
            for field in ("pct", "rmse", "drift", "bias", "mse"):
                a = torch.tensor([r[field] for r in selected], dtype=torch.float64)
                row[field] = float(a.mean())
                row[field+"_sd"] = float(a.std())
            summary.append(row)
    write_rows(DOC/"noise_training.csv", summary)


if __name__ == "__main__":
    main(sys.argv[1])
