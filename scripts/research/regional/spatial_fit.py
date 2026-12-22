"""Fit two separate single-image predictors to paired and RELAX training targets."""

import time

import pandas as pd
import torch
import torch.nn.functional as F
from adaptive_protocol import references
from study import record
from train import config
from train_suspicion import load_split

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional import EPS
from advpur.research.regional.spatial import SpatialEvidence


def setup(cfg):
    settings = cfg["spatial"]
    root = resolve_path(settings["output"])
    root.mkdir(exist_ok=True, parents=True)
    return settings, root


def fit_dir(cfg):
    settings, root = setup(cfg)
    if "logit_weight" in settings["fit"]:
        root = root / "bce"
        root.mkdir(exist_ok=True)
    return settings, root


def filename(root, seed):
    return root / f"spatial_{seed}.pt"


def load_evidence(cfg, seed=None, device="cuda"):
    s, root = fit_dir(cfg)
    seed = s["evidence_seed"] if seed is None else seed
    path = filename(root, seed)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if (
        weights["seed"] != seed
        or weights["settings"] != s["fit"]
        or weights["pairs"] != cfg["regional"]["pairs_sha256"]
        or weights["labels"]
        != file_hash(
            resolve_path(cfg["regional_metrics"]["training_labels"]) / "manifest.json"
        )
    ):
        raise ValueError("Unexpected spatial predictor or training source")
    net = SpatialEvidence()
    net.load_state_dict(weights["net"])
    net.to(device=device, memory_format=torch.channels_last)
    return net.eval().requires_grad_(False), file_hash(path)


def augment(x, delta, heat, n, step):
    ix = torch.randint(len(x), (n,), device=x.device)
    clean = x[ix]
    d = delta[ix]
    h = heat[ix]

    def rand():
        return torch.rand((n, 1, 1, 1), device=x.device)

    # Half the observations have heterogeneous support, one quarter are clean.
    cells = (2, 4, 6, 8)[step % 4]
    coarse = torch.rand((n, 1, cells, cells), device=x.device)
    mask = F.interpolate(
        (coarse > 0.5).float(), (128, 128), mode="bilinear", align_corners=False
    )
    mask = ((mask - 0.5) * (1 + 4 * rand()) + 0.5).clamp(0, 1)
    mask[: n // 4] = 0
    mask[n // 4 : n // 2] = 1
    a = 0.35 + 0.65 * rand()
    a[n // 4 : 3 * n // 8] = 1
    # Randomize the orientation of a subset of the existing training residuals.
    # Support and amplitude labels follow the actual input residual.
    d = torch.where(rand() < 0.2, d.flip(-1), d)
    d = torch.where(rand() < 0.2, d.flip(-2), d)
    obs = (clean + d * a * mask).clamp(0, 1)
    energy = (F.avg_pool2d(((obs - clean) / EPS).square(), 8) + 1e-8).sqrt()
    observed = obs * (0.91 + 0.18 * rand()) + 0.04 * (rand() - 0.5)
    observed = observed + torch.randn_like(observed) * rand().square() * (2.0 / 255)
    observed = torch.where(rand() < 0.5, (observed * 255).round() / 255, observed)
    return observed.clamp(0, 1), h, F.avg_pool2d(mask, 8), energy.clamp_max(1)


def losses(net, inputs, logit_weight=0.0):
    obs, heat, support, energy = inputs
    pred = net.scatter(obs)
    # A bounded Brier loss plus soft overlap prevents a flat prediction from
    # fitting the sparse map's many background pixels.
    s = pred.sigmoid()
    dice = (
        2
        * (s * heat).sum((-2, -1))
        / ((s.square() + heat.square()).sum((-2, -1)) + 1e-6)
    )
    scatter = 1 - dice.mean() + 4 * F.mse_loss(s, heat)
    if logit_weight:
        # A rare positive must receive a gradient even if sigmoid underflows.
        scatter = scatter + logit_weight * F.binary_cross_entropy_with_logits(
            pred, heat
        )
    pred_loc, pred_amp = net.contamination(obs).chunk(2, dim=1)
    location = F.binary_cross_entropy_with_logits(pred_loc, support)
    amplitude = F.mse_loss(pred_amp.sigmoid(), energy)
    return scatter, location, amplitude


@torch.no_grad()
def check(model, x, d, h, seed):
    rows = []
    for name, tensor in [("clean", x), ("half", x + 0.5 * d), ("pgd10", x + d)]:
        maps = [model(batch) for batch in tensor.split(48)]
        preds = {k: torch.cat([m[k] for m in maps]) for k in maps[0]}
        cosine = F.cosine_similarity(preds["scatter"].flatten(1), h.flatten(1))
        truth = (F.avg_pool2d(((tensor - x) / EPS).square(), 8)).sqrt()
        err = (preds["amplitude"] - truth).square().mean().sqrt()
        vals = torch.stack(
            [
                cosine.mean(),
                preds["support"].mean(),
                preds["amplitude"].mean(),
                truth.mean(),
                err,
            ]
        )
        if not vals.isfinite().all():
            raise ValueError("Nonfinite maps")
        rows.append([seed, name, len(tensor), *vals.tolist()])
    return rows


def main():
    torch.set_num_threads(3)
    cfg = config()
    s, root = fit_dir(cfg)
    spec = s["fit"]
    x, d, ids, source = load_split(cfg, "train")
    heat, labels = references(cfg, "train", ids)
    v, dv, vids, val = load_split(cfg, "val")
    hv, vlabels = references(cfg, "val", vids)
    if labels != vlabels or set(ids) & set(vids):
        raise ValueError("Training and validation data mismatch")
    heat = heat.cuda()
    hv = hv.cuda()
    record(
        root / "fit.json",
        {
            "cfg": cfg,
            "source": source,
            "labels": labels,
            "train": list(ids),
            "val": list(vids),
            "validation_data": val,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "policy": "fixed final step",
        },
    )
    report = []
    for seed in spec["seeds"]:
        torch.manual_seed(seed)
        path = filename(root, seed)
        if not path.exists():
            net = SpatialEvidence().to(device="cuda", memory_format=torch.channels_last)
            opt = torch.optim.AdamW(net.parameters(), lr=spec["lr"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, spec["steps"], eta_min=1e-4
            )
            start = time.monotonic()
            for step in range(1, spec["steps"] + 1):
                batch = augment(x, d, heat, spec["batch"], step)
                scatter, loc, amp = losses(net, batch, spec.get("logit_weight", 0))
                loss = scatter + loc + 5 * amp
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.scatter.parameters(), 5)
                torch.nn.utils.clip_grad_norm_(net.contamination.parameters(), 5)
                opt.step()
                sched.step()
                if step == 1 or step % 200 == 0:
                    values = torch.stack([scatter, loc, amp]).detach()
                    if not values.isfinite().all():
                        raise ValueError("Nonfinite training loss")
                    print(
                        seed,
                        step,
                        [round(v, 5) for v in values.tolist()],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            tmp = path.with_suffix(".pending")
            torch.save(
                {
                    "seed": seed,
                    "net": net.cpu().state_dict(),
                    "settings": spec,
                    "pairs": cfg["regional"]["pairs_sha256"],
                    "labels": labels,
                },
                tmp,
            )
            tmp.replace(path)
        model, digest = load_evidence(cfg, seed=seed)
        report.extend(check(model, v, dv, hv, seed))
        print(seed, digest, report[-3:], flush=True)
        df = pd.DataFrame(
            report,
            columns=[
                "seed",
                "view",
                "n",
                "cosine",
                "support",
                "amplitude",
                "truth",
                "rmse",
            ],
        )
        df.to_csv(root / "fit.csv", index=False)


if __name__ == "__main__":
    main()
