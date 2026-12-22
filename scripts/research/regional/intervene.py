"""Paired randomized regional DDIM interventions, restricted to train and val."""

import time

import torch
from study import data, model, record
from train import config, pairs

from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.research.regional.gain import features
from advpur.research.regional.routing import allocate, regional_ddim


def prior(cfg):
    backbone, process, info = load_diffusion(cfg, torch.device("cuda"))
    if info["sha256"] != cfg["regional"]["prior_sha256"]:
        raise ValueError("Wrong prior")
    sampling = dict(
        cfg["purification"],
        sampler="ddim",
        noise_steps=240,
        sampling_steps=9,
        ddim_eta=0.0,
    )
    backbone.to(memory_format=torch.channels_last)
    return (
        DiffusionPurifier(backbone, process, cfg["diffusion"]["model"], sampling)
        .eval()
        .requires_grad_(False)
    )


def margins(logits, y):
    active = torch.nn.functional.one_hot(y, logits.size(1)).bool()
    return logits[active] - logits.masked_fill(active, -torch.inf).amax(1)


def denoise(pur, x, noise, w):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return regional_ddim(pur, x, noise, w)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = config()
    g = cfg["gain"]
    out = resolve_path(g["output"])
    out.mkdir(parents=True, exist_ok=True)
    clf, val, labels, val_ids, meta = data(cfg, "val")
    ds = pairs(cfg, "train")
    clean, adv, y, ids = zip(*ds)
    if set(ids) & set(val_ids):
        raise ValueError("Overlapping splits")
    net, digest = model(cfg, cfg["regional"]["seeds"][0])
    pur = prior(cfg)
    meta.update(
        train_ids=ids,
        train=dataset_fingerprint(ds.original),
        restorer=digest,
        source=ds.manifest["recipe"]["attack_classifier"]["sha256"],
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
    )
    record(out / "intervene.json", meta)
    start = time.monotonic()
    for split, views, target in [
        ("train", (torch.stack(clean), torch.stack(adv)), torch.tensor(y)),
        ("val", (val["clean"], val["pgd10"]), labels),
    ]:
        rng = torch.Generator(device="cuda").manual_seed(g["intervention_seeds"][split])
        batch = g["batch"]
        rows = []
        for i in range(0, len(target), batch):
            sl = slice(i, i + batch)
            yy = target[sl].cuda()
            noise = torch.randn(views[0][sl].shape, device="cuda", generator=rng)
            # Uniformly choose eight of sixteen regions and then swap roles.
            ranks = torch.rand((len(yy), 16), device="cuda", generator=rng).argsort(1)
            w = allocate(((ranks < 8).float() * 2 - 1).view(-1, 1, 4, 4), (128, 128))
            observations = []
            effects = []
            for v in views:
                x = v[sl].cuda()
                observations.append(features(x, clf, net))
                high, low = [
                    margins(clf(denoise(pur, x, noise, sign * w)), yy)
                    for sign in (1, -1)
                ]
                effects.append(high - low)
            rows.append(
                (
                    torch.stack(observations, 1).cpu(),
                    torch.nn.functional.avg_pool2d(w, 8).cpu(),
                    torch.stack((effects[1], -effects[0]), 1).cpu(),
                )
            )
            print(
                split,
                min(i + batch, len(target)),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        result = [torch.cat(group) for group in zip(*rows)]
        if not all(t.isfinite().all() for t in result):
            raise ValueError("Nonfinite intervention")
        torch.save(
            dict(zip(("features", "mask", "effects"), result)), out / f"{split}.pt"
        )


if __name__ == "__main__":
    main()
