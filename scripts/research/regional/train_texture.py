"""Fit global contamination score with scale, brightness, and dither control."""

import time

import pandas as pd
import torch
import torch.nn.functional as F
from study import record
from train import config
from train_suspicion import load_split

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.gates import TextureGate


def observations(clean, delta, batch):
    idx = torch.randint(len(clean), (batch,), device=clean.device)
    x = clean[idx]

    def rand():
        return torch.rand((batch, 1, 1, 1), device=x.device)

    label = (rand() > 0.5).float()
    strength = 0.3 + 0.7 * rand()
    y = x + strength * label * delta[idx]
    y = y * (0.90 + 0.20 * rand()) + 0.06 * (rand() - 0.5)
    y = y + torch.randn_like(y) * rand().square() * 2.5 / 255
    y = torch.where(rand() > 0.5, (y * 255).round() / 255, y)
    return y.clamp(0, 1), label


def load_texture(cfg, seed):
    settings = cfg["texture"]
    path = resolve_path(settings["output"]) / f"texture_{seed}.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload["seed"] != seed
        or payload["steps"] != settings["steps"]
        or payload["pairs"] != cfg["regional"]["pairs_sha256"]
    ):
        raise ValueError("Unexpected texture weights")
    net = TextureGate()
    net.load_state_dict(payload["state"])
    return net.eval().requires_grad_(False).cuda().to(
        memory_format=torch.channels_last
    ), file_hash(path)


@torch.no_grad()
def assess(net, x, delta, seed):
    rng = torch.Generator(device=x.device).manual_seed(9661)
    probes = {
        "clean": x,
        "pgd25": x + 0.25 * delta,
        "pgd50": x + 0.5 * delta,
        "pgd100": x + delta,
        "gain": 0.9 * x,
        "contrast": (1.06 * x - 0.02).clamp(0, 1),
        "gaussian": (
            x + torch.randn(x.shape, device=x.device, generator=rng) * 2 / 255
        ).clamp(0, 1),
        "quantized50": ((x + 0.5 * delta) * 255).round() / 255,
    }
    rows = []
    for name, tensor in probes.items():
        logits = torch.cat([net(batch)[0] for batch in tensor.split(64)])
        g = logits.sigmoid()
        rows.append(
            [
                seed,
                name,
                len(g),
                float(g.mean()),
                float((g > 0.5).float().mean()),
                float(g.quantile(0.05)),
                float(g.quantile(0.95)),
            ]
        )
    return pd.DataFrame(rows, columns=["seed", "view", "n", "gate", "on", "p05", "p95"])


def main():
    torch.set_num_threads(4)
    cfg = config()
    s = cfg["texture"]
    root = resolve_path(s["output"])
    root.mkdir(parents=True, exist_ok=True)
    clean, delta, ids, train = load_split(cfg, "train")
    val, dv, vids, validation = load_split(cfg, "val")
    if set(ids) & set(vids):
        raise ValueError("Sample overlap")
    record(
        root / "train.json",
        {
            "config": cfg,
            "train": train,
            "val": validation,
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(),
        },
    )
    results = []
    for seed in s["seeds"]:
        torch.manual_seed(seed)
        net = TextureGate().cuda().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=s["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, s["steps"], eta_min=1e-4
        )
        start = time.monotonic()
        for step in range(1, s["steps"] + 1):
            x, y = observations(clean, delta, s["batch"])
            logit, _ = net(x)
            loss = F.binary_cross_entropy_with_logits(logit, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            sched.step()
            if step == 1 or step % 400 == 0:
                print(
                    seed,
                    step,
                    float(loss.detach()),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        if not torch.isfinite(loss):
            raise ValueError("Training diverged")
        torch.save(
            {
                "state": net.cpu().state_dict(),
                "steps": step,
                "seed": seed,
                "pairs": cfg["regional"]["pairs_sha256"],
            },
            root / f"texture_{seed}.pt",
        )
        net, _ = load_texture(cfg, seed)
        result = assess(net, val, dv, seed)
        print(result.round(4).to_string(index=False), flush=True)
        results.append(result)
        pd.concat(results).to_csv(root / "val.csv", index=False)


if __name__ == "__main__":
    main()
