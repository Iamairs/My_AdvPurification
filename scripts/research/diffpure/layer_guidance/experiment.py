"""Paired MSTAR cross-layer research experiment, separate from the base purifier."""
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aspect_discrimination"))
import paths
from paths import atomic_json, classifier, file_hash, init, json_hash, read, source
from data import dev_data, evaluation, gpu_memory, load, save, write_rows
import template_bank
from advpur.research.diffpure.layer_guidance import Regressor, References, early, encode, unit

ROOT = paths.ROOT / "outputs/diffpure/diagnostics/layer_guidance_20261223"
DOC = paths.ROOT / "docs/research/diffpure/layer_guidance/results"
RECIPE = dict(seed=9321, epochs=12, batch=48, lr=.001, steps=3, epsilon=8/255,
              step=3/255, loss="clean MSE + attacked MSE", pool=4)


def train(device):
    init(device, .16)
    spec = source()
    net = classifier(spec, device)
    train = dev_data(spec, "train")
    val = dev_data(spec, "val")
    if len(train["y"]) != 2334 or len(val["y"]) != 413 or set(train["ids"]) & set(val["ids"]):
        raise ValueError("Invalid train/val split")
    _, bank_hash = template_bank.restore("angle", spec, device)
    meta = dict(recipe=RECIPE, source=json_hash(spec), bank=bank_hash,
                train=json_hash(train["ids"]), val=json_hash(val["ids"]), code=file_hash(Path(__file__)))
    ROOT.mkdir(exist_ok=True, parents=True)
    paths.write_once(ROOT/"fit.json", meta)
    start = time.monotonic()
    x = train["raw"].to(device)
    y = train["y"].to(device)
    with torch.no_grad():
        target = torch.cat([encode(net, b)[0][-1] for b in x.split(48)])
        pooled = torch.cat([early(net,b) for b in x.split(48)])
        centers = torch.stack([target[y == k].mean(0) for k in range(10)])
    rows = []
    for mode in ("lr", "robust"):
        torch.manual_seed(RECIPE["seed"])
        head = Regressor().to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=RECIPE["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, RECIPE["epochs"], eta_min=.0001)
        gen = torch.Generator().manual_seed(RECIPE["seed"])
        for epoch in range(RECIPE["epochs"]):
            for ix in torch.randperm(len(x), generator=gen).split(RECIPE["batch"]):
                ref = target[ix]
                loss = F.mse_loss(head(pooled[ix]), ref)
                if mode == "robust":
                    raw = x[ix]
                    eps = RECIPE["epsilon"]
                    adv = (raw+torch.empty_like(raw).uniform_(-eps, eps)).clamp(0,1)
                    for _ in range(RECIPE["steps"]):
                        adv.requires_grad_()
                        risk = F.mse_loss(head(early(net, adv)), ref)
                        grad = torch.autograd.grad(risk, adv)[0]
                        adv = (raw + (adv.detach()+RECIPE["step"]*grad.sign()-raw).clamp(-eps, eps)).clamp(0,1)
                    loss = (loss + F.mse_loss(head(early(net, adv)), ref))/2
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
            with torch.no_grad():
                scores = []
                for key in ("raw","raw_current"):
                    pred = torch.cat([net.backbone.fc(head(early(net, b.to(device))))
                                      for b in val[key].split(48)])
                    scores.append(int((pred.argmax(1).cpu()==val["y"]).sum()))
            row = dict(model=mode, epoch=epoch+1, clean=scores[0], pgd10=scores[1], n=len(val["y"]),
                       seconds=round(time.monotonic()-start,1), peak_mib=gpu_memory(device))
            print(row, flush=True)
            rows.append(row)
        save(ROOT/(mode+".pt"),dict(state=head.cpu().state_dict(),centers=centers.cpu()),[json_hash(meta),mode])
    write_rows(DOC/"training.csv",rows)


def restore(spec, device):
    base = classifier(spec, device)
    bank, digest = template_bank.restore("angle", spec, device)
    meta = read(ROOT/"fit.json")
    if meta["recipe"] != RECIPE or meta["source"] != json_hash(spec) or digest != meta["bank"]:
        raise ValueError("Invalid training or template protocol")
    heads = {}
    for key in ("lr","robust"):
        pack = load(ROOT/(key+".pt"),[json_hash(meta),key])
        heads[key] = Regressor()
        heads[key].load_state_dict(pack["state"])
    return References(base, heads, bank, pack["centers"]).to(device).eval().requires_grad_(False)


if __name__ == "__main__":
    train(sys.argv[1])
