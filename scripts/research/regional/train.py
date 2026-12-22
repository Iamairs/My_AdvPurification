"""Train on the old PGD10 pairs only. Run from repository root with PYTHONPATH=src."""

import argparse
import json
import time

import torch
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import load_config, resolve_path
from advpur.common.data import PairedDataset, dataset_fingerprint, make_dataset
from advpur.research.regional import EPS, Restorer, energy


def config():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config", default="configs/experiments/research/regional/mstar.yaml"
    )
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    return load_config(args.config, args.set)


def pairs(cfg, split):
    r = cfg["regional"]
    path = resolve_path(r["pairs"])
    if file_hash(path / "manifest.json") != r["pairs_sha256"]:
        raise ValueError("Unexpected pair manifest")
    ds = PairedDataset(make_dataset(cfg, split), path)
    case = ds.manifest["recipe"]["attack"]
    if (
        case["steps"] != 10
        or case["algorithm"] != "pgd"
        or abs(case["epsilon"] - EPS) > 1e-8
    ):
        raise ValueError("Expected PGD10 8/255")
    return ds


def main():
    cfg = config()
    torch.set_num_threads(4)
    r = cfg["regional"]
    out = resolve_path(r["output"])
    out.mkdir(exist_ok=True, parents=True)
    data = pairs(cfg, "train")
    clean, adv, _, ids = zip(*data)
    x = torch.stack(clean).cuda()
    delta = torch.stack(adv).cuda() - x
    if delta.abs().max() > EPS + 2e-6:
        raise ValueError("Train perturbation outside budget")
    meta = {
        "cfg": cfg,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "train": dataset_fingerprint(data.original),
        "ids": ids,
        "source": data.manifest["recipe"]["attack_classifier"]["sha256"],
    }
    (out / "train.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    for seed in r["seeds"]:
        torch.manual_seed(seed)
        net = Restorer().cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, r["train_steps"], eta_min=0.0001
        )
        start = time.monotonic()
        batch = r["batch"]
        for step in range(1, r["train_steps"] + 1):
            ix = torch.randint(len(x), (batch,), device=x.device)
            # 1/4 clean, 1/4 spatially attenuated, 1/2 original paired observations.
            m = batch // 4
            mask = torch.ones((batch, 1, 4, 4), device=x.device)
            mask[:m] = 0
            mask[m : 2 * m].uniform_()
            d = delta[ix] * F.interpolate(
                mask, x.shape[2:], mode="bilinear", align_corners=False
            )
            observed = (x[ix] + d).contiguous(memory_format=torch.channels_last)
            correction, score = net(observed)
            error = (correction - d) / EPS
            pixel = error.square().mean()
            coarse = F.avg_pool2d(error, 4).square().mean()
            local = F.mse_loss(score, energy(d))
            loss = pixel + 2 * coarse + 4 * local
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            if step == 1 or step % 250 == 0:
                print(
                    seed,
                    step,
                    [round(t.item(), 6) for t in (pixel, coarse, local)],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        torch.save(
            {
                "weights": net.cpu().state_dict(),
                "seed": seed,
                "steps": step,
                "pairs": r["pairs_sha256"],
            },
            out / f"restorer_{seed}.pt",
        )


if __name__ == "__main__":
    main()
