"""Follow-up only: transplant old training perturbations, and match clean edit sizes."""

import argparse
import json
from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.common.models.diffusion import load_diffusion
from collect_noise_gap import gap
from fit_structure_gap import (
    load,
    describe,
    METHODS,
    Head,
    masked,
    normalize,
    SEEDS,
    STEPS,
    long,
)
from probe_trajectory_information import rms
from score_structure_gap import infer, score
from summarize_trajectory_information import write


@torch.no_grad()
def extra(root, out, dev):
    cfg = json.loads((root / "metadata.json").read_text(encoding="utf8"))["config"]
    settings = json.loads((out / "settings.json").read_text(encoding="utf8"))
    model, process, info = load_diffusion(cfg, dev)
    assert info["sha256"] == settings["parent"]["ema"]
    changes = []
    pool = []
    control = []
    for split, nchips in (("train", 320), ("test", 200)):
        for j in range(0, nchips, 10):
            key = f"{split}_{j:03d}.pt"
            path = out.parent / "trajectory_information" / key
            src = torch.load(path, weights_only=True)
            cache = torch.load(out.parent / "noise_gap" / key, weights_only=True)
            assert file_hash(path) == cache["source"]
            noise = cache["noise"].to(dev)
            clean = src["views"]["clean"]["x"].to(dev)
            t = torch.full((len(clean),), 179, device=dev, dtype=torch.long)

            def response(v):
                def read(n):
                    state = process.q_sample(2 * v - 1, t, noise=n)
                    return gap(
                        v, state, n, model(state, t)[:, :1], settings["parent"]["alpha"]
                    )[0]

                return 255 * F.avg_pool2d(long((read(noise) + read(-noise)) * 0.5), 4)

            if split == "train":
                perturb = src["views"]["pgd10"]["x"].to(dev) - clean
                assert src["labels"].unique().numel() == 10
                new = (clean + perturb.roll(1, 0)).clamp(0, 1)
                changes.append(describe(new).cpu())
                pool.append(response(new).cpu())
            else:
                # Equal global input RMS. Attenuate texture vs attenuate broad brightness.
                saved = torch.load(out / key, weights_only=True)
                low = (clean - 0.25 * long(clean)).clamp(0, 1)
                cells = F.pixel_unshuffle(clean, 4)
                d = F.pixel_shuffle(cells.mean(1, keepdim=True) - cells, 4)
                scale = rms(low - clean) / rms(d)
                assert (scale < 1).all()
                fine = clean + d * scale[:, None, None, None]
                torch.testing.assert_close(
                    rms(low - clean), rms(fine - clean), atol=1e-6, rtol=1e-5
                )
                ref = saved["routes"]["clean"][:, :1].to(dev)
                a = rms(saved["edits"]["broad"]["response"].to(dev) - ref)
                b = rms(response(fine) - ref)
                for i, sid in enumerate(src["ids"]):
                    control.append(
                        dict(
                            sample=sid,
                            label=int(src["labels"][i]),
                            input_rms=255 * rms(low - clean)[i].item(),
                            broad=a[i].item(),
                            fine=b[i].item(),
                        )
                    )
    write(out / "matched.csv", control)
    print("matched control", sum(r["fine"] for r in control) / len(control), flush=True)
    return torch.cat(changes), torch.cat(pool)


def main(root):
    dev = torch.device("cuda")
    out = root / "spatial/structure_gap"
    feat, q = extra(root, out, dev)
    sets = {k: load(out, k) for k in ("train", "val", "test")}
    tr = sets["train"]
    train = torch.cat([tr["x"], tr["q"][:, :, :1]], 2).to(dev)
    swapped = torch.cat((feat, q), 1).to(dev)
    samples = {
        "swap": torch.stack((train[0], swapped)),
        "mix": torch.stack((train[0], train[1], swapped)),
    }
    dims = (0, 1, 3, 4)
    stats = {
        k: (v.mean(dims, keepdim=True), v.std(dims, keepdim=True).clamp_min(1e-6))
        for k, v in samples.items()
    }
    norm = {k: normalize(v, stats[k]) for k, v in samples.items()}
    columns = {name: METHODS[name][0] for name in ("level_q", "structure_q")}
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        net = Head()
        models = nn.ModuleDict(
            {k + "_" + m: deepcopy(net) for k in samples for m in columns}
        ).to(dev)
        opt = torch.optim.AdamW(models.parameters(), lr=0.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0002)
        log = []
        for step in range(STEPS):
            ix = torch.randint(train.shape[1], (12,), generator=rng)
            losses = []
            for k, v in norm.items():
                choice = torch.ones(12, dtype=torch.long)
                if k == "mix":
                    choice[6:] = 2
                batch = torch.cat([v[0, ix], v[choice, ix]])
                target = samples[k][choice, ix, -1:] - samples[k][0, ix, -1:]
                target = torch.cat([torch.zeros_like(target), target])
                for m, cols in columns.items():
                    losses.append(
                        (models[k + "_" + m](masked(batch, cols)) - target)
                        .square()
                        .mean()
                    )
            opt.zero_grad(set_to_none=True)
            loss = torch.stack(losses)
            loss.sum().backward()
            opt.step()
            sched.step()
            log.append(loss.detach())
        assert torch.stack(log).isfinite().all()
        with torch.no_grad():
            for k in samples:
                for m, cols in columns.items():
                    key = k + "_" + m
                    for path in range(2):
                        for split in ("val", "test"):
                            data = sets[split]
                            pred = infer(
                                models[key],
                                cols,
                                data["x"],
                                data["q"][:, :, path : path + 1],
                                [v.cpu() for v in stats[k]],
                                "attack",
                                dev,
                            )
                            if path == 0 and split == "val":
                                threshold = torch.quantile(pred[0].abs(), 0.95)
                            score(data, pred, split, key, seed, path, threshold, rows)
        torch.save(
            dict(
                weights=models.cpu().state_dict(),
                stats={k: [z.cpu() for z in s] for k, s in stats.items()},
                loss=torch.stack(log).cpu(),
                seed=seed,
                settings=file_hash(out / "settings.json"),
            ),
            out / f"swap_{seed}.pt",
        )
        print(seed, len(rows), flush=True)
    write(out / "controls.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    torch.set_num_threads(3)
    main(ROOT / args.trace)
