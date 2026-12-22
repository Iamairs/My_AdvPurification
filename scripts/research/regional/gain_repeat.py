"""Check intervention repeatability with fresh noise, without fitting or selection."""

from itertools import combinations

import pandas as pd
import torch
from gain_eval import diagnostics, read
from intervene import denoise, margins, prior
from study import data, model, record
from train import config

from advpur.common.config import resolve_path
from advpur.research.regional.gain import GainPurifier, GainRouter
from advpur.research.regional.routing import allocate


def gradient_check(x, clf, net, pur, router, beta):
    torch.manual_seed(9759)
    x = x[:1].cuda().requires_grad_()
    noise = torch.randn_like(x)
    stats = {}
    for method in ["gain", "gated_attention"]:
        module = (
            GainPurifier(pur, clf, net, router, beta, method)
            .eval()
            .requires_grad_(False)
        )
        z, maps = module(x, noise, return_maps=True)
        objective = clf(z).square().mean()
        for key, scalar in [("T", maps["T"].square().mean()), ("logits", objective)]:
            grad = torch.autograd.grad(scalar, x, retain_graph=key == "T")[0]
            if not grad.isfinite().all() or grad.abs().max() == 0:
                raise ValueError("Invalid input gradient")
            stats[f"{method}_{key}_l2"] = grad.norm().item()
    return stats


@torch.no_grad()
def repeat(cfg, pur, clf, views, labels, val, seed):
    g = cfg["gain"]
    replay = torch.Generator(device="cuda").manual_seed(g["intervention_seeds"]["val"])
    fresh = torch.Generator(device="cuda").manual_seed(seed)
    results = []
    for i in range(0, len(labels), g["batch"]):
        sl = slice(i, i + g["batch"])
        yy = labels[sl].cuda()
        shape = views["clean"][sl].shape
        torch.randn(shape, device="cuda", generator=replay)
        ranks = torch.rand((len(yy), 16), device="cuda", generator=replay).argsort(1)
        w = allocate(((ranks < 8).float() * 2 - 1).view(-1, 1, 4, 4), (128, 128))
        torch.testing.assert_close(
            torch.nn.functional.avg_pool2d(w, 8).cpu(), val["mask"][sl], rtol=0, atol=0
        )
        noise = torch.randn(shape, device="cuda", generator=fresh)
        effects = []
        for view in ("pgd10", "clean"):
            x = views[view][sl].cuda()
            high, low = [
                margins(clf(denoise(pur, x, noise, s * w)), yy) for s in (1, -1)
            ]
            effects.append(high - low)
        results.append(torch.stack([effects[0], -effects[1]], 1).cpu())
    return torch.cat(results)


def main():
    torch.set_num_threads(4)
    cfg = config()
    g = cfg["gain"]
    root = resolve_path(g["output"])
    info = read(root / "intervene.json")
    clf, views, labels, ids, meta = data(cfg, "val")
    net, digest = model(cfg, cfg["regional"]["seeds"][0])
    pur = prior(cfg)
    payload = torch.load(root / "router.pt", map_location="cpu", weights_only=True)
    if (
        list(ids) != info["ids"]
        or digest != payload["restorer"]
        or meta["classifier"] != payload["classifier"]
        or payload["prior"] != cfg["regional"]["prior_sha256"]
        or meta["data"] != info["data"]
    ):
        raise ValueError("Unexpected weights or validation data")
    router = GainRouter(**payload["params"])
    val = torch.load(root / "val.pt", map_location="cpu", weights_only=True)
    effects = {g["intervention_seeds"]["val"]: val["effects"]}
    for seed in (9175, 9176):
        effects[seed] = repeat(cfg, pur, clf, views, labels, val, seed)
        print("repeat", seed, flush=True)
    rows = []
    for one, two in combinations(effects, 2):
        for k, name in enumerate(["benefit", "cost"]):
            a, b = effects[one][:, k], effects[two][:, k]
            rows.append(
                [
                    name,
                    one,
                    two,
                    torch.corrcoef(torch.stack([a, b]))[0, 1].item(),
                    (a * b > 0).float().mean().item(),
                ]
            )
    table = pd.DataFrame(
        rows, columns=["effect", "seed1", "seed2", "corr", "same_sign"]
    )
    table.to_csv(root / "repeat.csv", index=False)
    print(table)
    torch.save(effects, root / "repeat.pt")
    val["effects"] = torch.stack(list(effects.values())).mean(0)
    record(root / "mean_diagnostics.json", diagnostics(router, val))
    stats = gradient_check(
        views["pgd10"], clf, net, pur, router.cuda(), payload["beta"]
    )
    print(stats)
    record(root / "gradients.json", stats)


if __name__ == "__main__":
    main()
