"""Train an auxiliary ResNet-18 using only the two development splits."""
from __future__ import annotations

import math
import time

import torch
from torch.nn import functional as F

from ...common.artifacts import atomic_json, file_hash
from ...common.evaluation.arithmetic import arithmetic_identity
from .resources import development, folder, res, train_identity


def project(x, candidate, eps):
    return (x + (candidate - x).clamp(-eps, eps)).clamp(0, 1)


def pgd(model, x, y, plan, *, kl, steps):
    """Maximize KL for training, maximize true-label CE for validation."""
    if model.training or steps < 1:
        raise ValueError("Run the inner maximization in eval mode with at least one step")
    eps = plan["epsilon"]
    with torch.no_grad():
        if kl:
            target = model(x).softmax(1)
            adv = project(x, x + 0.001 * torch.randn_like(x), eps)
        else:
            adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        scores = model(adv.requires_grad_(True))
        loss = F.kl_div(scores.log_softmax(1), target, reduction="sum") if kl else F.cross_entropy(scores, y)
        grad, = torch.autograd.grad(loss, adv)
        adv = project(x, adv.detach() + plan["step_size"] * grad.sign(), eps)
    return adv.detach()


def translate(x, paired, pad):
    """Use the same random crop on a clean image and its registered PGD image."""
    if not pad:
        return x, paired
    n, _, h, w = x.shape
    z = F.pad(torch.cat((x, paired), 1), [pad]*4, mode="reflect")
    offset = torch.randint(2*pad+1, (2, n, 1, 1), device=x.device)
    rows = offset[0] + torch.arange(h, device=x.device)[None, :, None]
    cols = offset[1] + torch.arange(w, device=x.device)[None, None, :]
    idx = (rows*(w+2*pad)+cols).reshape(n, 1, -1).expand(-1, z.size(1), -1)
    return z.flatten(2).gather(2, idx).view(n, z.size(1), h, w).chunk(2, 1)


def mixed(model, x, paired, y, eps):
    """One extra view per chip. Each batch includes all three perturbation types."""
    size = len(x)//3
    if not size:
        raise ValueError("Need at least three examples per training batch")
    # The input batch is shuffled at every epoch.
    sub = x[:size].detach().requires_grad_(True)
    grad, = torch.autograd.grad(F.cross_entropy(model(sub), y[:size]), sub)
    fgsm = (sub.detach()+eps*grad.sign()).clamp(0, 1)
    u = x[size:2*size]
    scale = torch.empty_like(u[:, :, :1, :1]).uniform_(0.125*eps, eps)
    noisy = (u+torch.empty_like(u).uniform_(-1, 1)*scale).clamp(0, 1)
    return torch.cat((fgsm, noisy, paired[2*size:]), 0)


def objective(clean, adv, aug, y, beta, weight):
    natural = F.cross_entropy(clean, y)
    # As in TRADES, propagate through both sides of the outer KL.
    ref = clean.softmax(1)
    robust = F.kl_div(adv.log_softmax(1), ref, reduction="batchmean")
    extra = F.kl_div(aug.log_softmax(1), ref, reduction="batchmean")
    total = natural+beta*((1-weight)*robust+weight*extra)
    return total, torch.stack((total, natural, robust, extra)).detach()


def validate(model, split, plan, device, smoke=False):
    model.eval()
    batch = plan["batch"]
    n = min(8, len(split)) if smoke else len(split)
    hits = torch.zeros(3, device=device, dtype=torch.long)
    torch.manual_seed(plan["validation_seed"])
    for start in range(0, n, batch):
        x, paired, y = (a[start:min(n, start+batch)].to(device)
                        for a in (split.clean, split.observed, split.labels))
        adv = pgd(model, x, y, plan, kl=False, steps=2 if smoke else plan["val_steps"])
        with torch.no_grad():
            pred = model(torch.cat((x, paired, adv))).argmax(1).view(3, len(y))
            hits += (pred == y).sum(1)
    clean, cached, adaptive = hits.tolist()
    return dict(n=n, clean=clean, fixed_pgd10=cached, adaptive_ce=adaptive,
                selection=clean+adaptive)


def train(cfg, device, *, smoke=False):
    data = development(cfg)
    plan = cfg["agdm"]["auxiliary"]
    identity = train_identity(cfg, data)
    root = folder(cfg)/("smoke" if smoke else "auxiliary")
    dest, state = root/"training.json", root/"last.pt"
    model, _ = res.frozen_reader(cfg, data, device)
    model.requires_grad_(True).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=plan["lr"], momentum=plan["momentum"],
                          weight_decay=plan["weight_decay"])
    epochs = 1 if smoke else plan["epochs"]
    count = 12 if smoke else len(data["train"])
    size = 6 if smoke else plan["batch"]
    history = []
    best = None
    if not smoke and dest.is_file():
        record = res.read_json(dest)
        if record["identity"] != identity or record["code"] != file_hash(__file__):
            raise ValueError("Different training protocol in existing directory")
        if record["status"] == "complete" and file_hash(root/"best.pt") == record["best"]["sha256"]:
            print("Already complete", record["best"])
            return
        payload = torch.load(state, map_location="cpu", weights_only=True)
        if payload["identity"] != identity:
            raise ValueError("Cannot resume a different dataset")
        model.load_state_dict(payload["model"])
        opt.load_state_dict(payload["optimizer"])
        history, best = payload["history"], payload["best"]
    train_set = data["train"]
    arrays = [a[:count].to(device) for a in (train_set.clean, train_set.observed, train_set.labels)]
    for epoch in range(len(history)+1, epochs+1):
        t0 = time.perf_counter()
        torch.manual_seed(plan["seed"] + epoch)
        lr = plan["end_lr"]+(plan["lr"]-plan["end_lr"])*0.5*(1+math.cos(math.pi*(epoch-1)/epochs))
        opt.param_groups[0]["lr"] = lr
        stats = torch.zeros(4, device=device)
        for idx in torch.randperm(count, device=device).split(size):
            x, pair, y = (a[idx] for a in arrays)
            x, pair = translate(x, pair, plan["pad"])
            model.eval()
            adv = pgd(model, x, y, plan, kl=True, steps=2 if smoke else plan["train_steps"])
            aug = mixed(model, x, pair, y, plan["epsilon"])
            opt.zero_grad(set_to_none=True)
            model.train()
            logits = model(torch.cat((x, adv, aug), 0)).chunk(3)
            loss, parts = objective(*logits, y, plan["beta"], plan["mix_weight"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), plan["max_grad_norm"])
            opt.step()
            stats += parts*len(idx)
        val = validate(model, data["val"], plan, device, smoke)
        losses = dict(zip(("total", "ce", "kl_pgd", "kl_mix"), (stats/count).tolist()))
        if not all(map(math.isfinite, losses.values())):
            raise FloatingPointError("Nonfinite TRADES loss")
        history.append(dict(epoch=epoch, lr=lr, loss=losses, val=val, seconds=time.perf_counter()-t0))
        if best is None or (val["selection"], val["adaptive_ce"]) > (best["selection"], best["adaptive_ce"]):
            sha = res.save_tensor(root/"best.pt", dict(identity=identity, model=model.state_dict(), epoch=epoch))
            best = dict(epoch=epoch, sha256=sha, **val)
        if not smoke:
            res.save_tensor(state, dict(identity=identity, model=model.state_dict(),
                                        optimizer=opt.state_dict(), history=history, best=best))
        atomic_json(dest, dict(status="smoke" if smoke else ("complete" if epoch == epochs else "training"),
                               identity=identity, code=file_hash(__file__), torch=torch.__version__,
                               arithmetic=arithmetic_identity(), best=best, history=history))
        print(f"epoch {epoch}/{epochs}, loss {losses['total']:.4f}, clean/fixed/PGD "
              f"{val['clean']}/{val['fixed_pgd10']}/{val['adaptive_ce']} of {val['n']}, "
              f"best {best['epoch']}, {history[-1]['seconds']:.1f}s", flush=True)
