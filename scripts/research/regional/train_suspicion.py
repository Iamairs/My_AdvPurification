"""Train a local score with spatially attenuated observations. No test cache access."""

import time

import pandas as pd
import torch
import torch.nn.functional as F
from study import record
from train import config, pairs

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.common.data import dataset_fingerprint
from advpur.research.regional.gates import LocalSuspicion, calibrate, calibrated


def load_split(cfg, split):
    ds = pairs(cfg, split)
    a, b, _, ids = zip(*ds)
    x = torch.stack(a).cuda()
    delta = torch.stack(b).cuda() - x
    if delta.abs().max() > 8 / 255 + 2e-6:
        raise ValueError("Training pair budget")
    return x, delta, ids, dataset_fingerprint(ds.original)


def examples(clean, delta, batch):
    # Half of each batch is locally or globally contaminated, with held-out scales
    # covered by continuous interpolation. Brightness and sensor noise vary in both.
    idx = torch.randint(len(clean), (batch,), device=clean.device)
    x = clean[idx]

    def rand(count=batch):
        return torch.rand((count, 1, 1, 1), device=x.device)

    m = batch // 3
    amp = 0.25 + 0.75 * rand()
    mask = torch.ones((batch, 1, 4, 4), device=x.device)
    mask[:m] = 0
    mask[m : 2 * m] = (torch.rand_like(mask[m : 2 * m]) > 0.5).float()
    observed = (
        x
        + F.interpolate(mask, (128, 128), mode="bilinear", align_corners=False)
        * amp
        * delta[idx]
    )
    observed = observed * (0.91 + 0.18 * rand()) + 0.04 * (rand() - 0.5)
    observed = observed + torch.randn_like(observed) * rand().square() * 2 / 255
    observed = torch.where(rand() > 0.5, (observed * 255).round() / 255, observed)
    target = F.interpolate(mask, (16, 16), mode="bilinear", align_corners=False)
    return observed.clamp(0, 1), target


@torch.no_grad()
def predict(net, tensor):
    return torch.cat([net(x).sigmoid() for x in tensor.split(64)])


def build(cfg):
    return LocalSuspicion().cuda().to(memory_format=torch.channels_last)


def load_suspicion(cfg):
    s = cfg["suspicion"]
    path = resolve_path(s["output"]) / "suspicion.pt"
    p = torch.load(path, weights_only=True, map_location="cpu")
    if p["settings"] != s or p["pairs"] != cfg["regional"]["pairs_sha256"]:
        raise ValueError("Different suspicion model")
    net = build(cfg)
    net.load_state_dict(p["state"])
    return net.eval().requires_grad_(False), p["calibration"].cuda(), file_hash(path)


def main():
    torch.set_num_threads(4)
    cfg = config()
    s = cfg["suspicion"]
    root = resolve_path(s["output"])
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(s["seed"])
    clean, delta, ids, source = load_split(cfg, "train")
    val, dv, valids, vsource = load_split(cfg, "val")
    if set(ids) & set(valids):
        raise ValueError("Sample overlap")
    record(
        root / "train.json",
        {
            "config": cfg,
            "train": source,
            "val": vsource,
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(),
        },
    )
    net = build(cfg)
    optim = torch.optim.AdamW(net.parameters(), lr=s["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, s["steps"], eta_min=1e-4)
    start = time.monotonic()
    for step in range(1, s["steps"] + 1):
        observed, target = examples(clean, delta, s["batch"])
        logits = net(observed)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        if step == 1 or step % 200 == 0:
            print(
                step,
                float(loss.detach()),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    net.eval()
    clean_score = predict(net, clean).mean((1, 2, 3))
    weak_score = predict(net, clean + 0.5 * delta).mean((1, 2, 3))
    calibration = calibrate(clean_score, weak_score)
    print(
        "train tails",
        clean_score.quantile(0.995).item(),
        weak_score.quantile(0.05).item(),
        calibration.tolist(),
    )
    if not torch.isfinite(calibration).all():
        raise ValueError("Nonfinite model")
    torch.save(
        {
            "settings": s,
            "state": net.cpu().state_dict(),
            "calibration": calibration.cpu(),
            "pairs": cfg["regional"]["pairs_sha256"],
        },
        root / "suspicion.pt",
    )
    net, calibration, _ = load_suspicion(cfg)
    probes = {
        "clean": val,
        "pgd25": val + 0.25 * dv,
        "pgd50": val + 0.5 * dv,
        "pgd100": val + dv,
        "gain": 0.9 * val,
        "contrast": (1.06 * val - 0.02).clamp(0, 1),
        "gaussian": (val + torch.randn_like(val) * 2 / 255).clamp(0, 1),
        "quantized50": ((val + 0.5 * dv) * 255).round() / 255,
    }
    rows = []
    for view, x in probes.items():
        a = predict(net, x).mean((1, 2, 3))
        g = calibrated(a, calibration)
        rows.append(
            [
                view,
                len(x),
                a.mean().item(),
                g.mean().item(),
                (g > 0.5).float().mean().item(),
                g.quantile(0.05).item(),
                g.quantile(0.95).item(),
            ]
        )
    table = pd.DataFrame(
        rows, columns=["view", "n", "mean_A", "gate", "on", "p05", "p95"]
    )
    table.to_csv(root / "val.csv", index=False)
    print(table)


if __name__ == "__main__":
    main()
