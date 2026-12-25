"""Fit a conventional image-to-image denoiser to Gaussian noise at one fixed strength."""
import sys
import time

import torch
from torch.nn import functional as F

from common import (DOC, OUT, atomic_json, begin, dev_data, fetch, gpu_memory, json_hash, load,
                    paths, read, save, sha, tr, train_id, valid, write_rows)
from sweep import cohort, extract, filters, results
from sweep_score import record
from advpur.research.diffpure.reference_mechanism import denoiser

BS = 12
EPOCHS = 24


def fit(spec, device, model, pur, name, meta):
    clean = dev_data(spec, "train")["raw"]
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS, eta_min=5e-5)
    folder = OUT/"plain"/name
    log = []
    seed = meta["seed"]
    for epoch in range(EPOCHS):
        path = folder / f"{epoch}.pt"
        key = [json_hash(meta), epoch]
        if valid(path, key):
            ckpt = load(path, key)
            model.load_state_dict(ckpt["model"])
            optim.load_state_dict(ckpt["optimizer"])
            sched.load_state_dict(ckpt["scheduler"])
            log.append(ckpt["row"])
            continue
        model.train()
        rng = torch.Generator(device=device).manual_seed(seed+100*epoch)
        order = torch.randperm(len(clean), generator=torch.Generator().manual_seed(seed+epoch))
        mse, raw = 0., 0.
        for ix in order.split(BS):
            x = clean[ix].to(device)
            eps = torch.randn(x.shape, device=device, generator=rng)
            noisy = filters.corrupt(pur.process, x, eps, 180)[0]
            pred = model(noisy)
            loss = F.mse_loss(pred, x)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            mse += float(loss.detach())*len(ix)
            raw += float(F.mse_loss(((noisy+1)/2).clamp(0, 1), x))*len(ix)
        sched.step()
        if not 0 < mse < len(clean):
            raise ValueError("Invalid training loss")
        row = dict(epoch=epoch+1, train_mse=mse/len(clean), noisy_mse=raw/len(clean))
        log.append(row)
        save(path, dict(model=model.state_dict(), optimizer=optim.state_dict(), scheduler=sched.state_dict(),
                        row=row), key)
        print(name, row, gpu_memory(device), flush=True)
    write_rows(DOC/f"{name}_training.csv", log)
    return model.eval().requires_grad_(False)


def main(device):
    start = time.monotonic()
    spec = begin(device)
    seed = 42025
    torch.manual_seed(seed)
    net, pur = paths.classifier(spec, device), paths.purifier(spec, device)
    torch.manual_seed(seed)
    model = denoiser.Denoiser().to(device)
    name = "cnn_180"
    meta = dict(train=train_id(spec), code=sha(denoiser.__file__), script=sha(__file__), seed=seed,
                parameters=sum(p.numel() for p in model.parameters()), device=device,
                batch=BS, epochs=EPOCHS, level=180, torch=str(torch.__version__))
    paths.write_once(DOC/"plain.json", meta)
    model = fit(spec, device, model, pur, name, meta)
    score, train = [], fetch(spec, "train", "clean")
    for split in ("train", "val", "test"):
        path = OUT/"plain"/name/f"{split}.pt"
        key = [json_hash(meta), split]
        if not valid(path, key):
            def transform(x, eps):
                return model(filters.corrupt(pur.process, x, eps, 180)[0])
            group = extract(net, pur, name, cohort(spec, split, device), device, fn=transform)
            save(path, group, key)
        group = load(path, key)
        if split == "train":
            assert group["ids"] == train["ids"]
            inputs = group["stats"]["clean"]
        else:
            raw = results(spec, "raw", split)
            assert raw["ids"] == group["ids"] and torch.equal(raw["y"], group["y"])
            teacher = tr.blocks(raw["stats"]["clean"])[3][:, :512]
            items = {}
            with torch.no_grad():
                record(paths.classifier(spec, "cpu"), name, inputs, group,
                       train["deep"][:, 0], split, teacher, score, items)
            write_rows(DOC/f"{name}_{split}_pred.csv", list(items.values()))
            print(split, [r["correct"] for r in score if r["layers"] == "123" and r["split"] == split])
    write_rows(DOC/"plain_scores.csv", score)
    atomic_json(DOC/"plain_run.json", dict(peak=gpu_memory(device), seconds=time.monotonic()-start,
                                         protocol=json_hash(meta)))


if __name__ == "__main__":
    main(sys.argv[1])
