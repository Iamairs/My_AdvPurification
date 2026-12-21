"""Single-view response estimators with matched inputs, labels and budgets."""

import argparse
from copy import deepcopy
import time

import torch
from torch import nn
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from advpur.research.diffpure.bias import Bias, box
from advpur.research.diffpure.bias_bands import radial_dct
from fit_noise_gap import protocol
from probe_trajectory_information import SEEDS, long

# Last channel is the observed response. No paired or class data are input features.
GROUPS = {
    "level": (0, 1, 2),
    "neighborhood": (3, 4, 5, 6),
    "texture": (7, 8, 9),
    "tails": (10, 11, 12, 13),
    "position": (14, 15),
}
ALL = tuple(range(16))
METHODS = {
    # columns, target, inputs seen in training
    "level_clean": (GROUPS["level"], "normal", "clean"),
    "structure_clean": (ALL, "normal", "clean"),
    "structure_pair": (ALL, "normal", "pair"),
    "normal_with_q": (ALL + (16,), "normal", "pair"),
    "q_only": ((16,), "attack", "pair"),
    "level_q": ((0, 16), "attack", "pair"),
    "texture_q": (tuple(range(7, 14)) + (16,), "attack", "pair"),
    "structure_q": (ALL + (16,), "attack", "pair"),
}
STEPS = 500


def project(v):
    return radial_dct(v, high=1 / 8)


def describe(x):
    cells = F.pixel_unshuffle(x, 4)
    m = cells.mean(1, keepdim=True)
    sd = cells.std(1, keepdim=True, unbiased=False)
    coarse = box(m, 9)
    fine = box(m, 3)
    up = cells.amax(1, keepdim=True) - m
    down = m - cells.amin(1, keepdim=True)
    grad = lambda axis: F.avg_pool2d(
        F.pad(
            x.diff(dim=axis).abs(),
            (0, 1, 0, 0) if axis == -1 else (0, 0, 0, 1),
            mode="replicate",
        ),
        4,
    )
    axis = torch.linspace(-1, 1, 32, device=x.device)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.cat(
        [
            m,
            m.square(),
            m.pow(3),
            m - fine,
            m - coarse,
            (m - coarse).abs(),
            (box(m.square(), 5) - box(m, 5).square()).clamp_min(0).sqrt(),
            sd,
            grad(-1),
            grad(-2),
            up,
            down,
            (cells > 0.70).float().mean(1, keepdim=True),
            (cells < 0.15).float().mean(1, keepdim=True),
            (xx.square() + yy.square()).expand_as(m),
            yy.expand_as(m),
        ],
        1,
    )


def load(out, split):
    proto, _ = protocol(out.parent / "noise_gap")
    ids = proto[split]["ids"]
    names = ["clean", "pgd", "autoattack"] if split == "test" else ["clean", "pgd10"]
    features, truth, labels, qs = [], [], [], []
    edits = {}
    for j in range(0, len(ids), 10):
        path = out / f"{split}_{j:03d}.pt"
        parent = out.parent / "trajectory_information" / path.name
        data = torch.load(path, weights_only=True)
        assert (
            data["source"] == file_hash(parent) and list(data["ids"]) == ids[j : j + 10]
        )
        src = torch.load(parent, weights_only=True)
        labels.append(src["labels"])
        x = torch.stack([src["views"][k]["x"] for k in names])
        features.append(describe(x.flatten(0, 1)).unflatten(0, (len(x), -1)))
        q = torch.stack([data["routes"][k] for k in names])
        qs.append(q)
        truth.append(
            (255 * F.avg_pool2d(long((x - x[:1]).flatten(0, 1)), 4)).unflatten(
                0, (len(x), -1)
            )
        )
        for key, stat in data["edits"].items():
            for field, v in stat.items():
                edits.setdefault((key, field), []).append(v)
    return dict(
        x=torch.cat(features, 1),
        q=torch.cat(qs, 1),
        raw=torch.cat(truth, 1),
        names=names,
        ids=ids,
        labels=torch.cat(labels),
        edits={k: torch.cat(v) for k, v in edits.items()},
    )


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Bias(False).net
        self.net[0] = nn.Conv2d(17, 24, 3, padding=1)

    def forward(self, features):
        return project(12 * self.net(features).tanh())


def masked(x, columns):
    mask = x.new_zeros(17)
    mask[list(columns)] = 1
    return x * mask.view(1, -1, 1, 1)


def normalize(data, stats):
    return (data - stats[0]) / stats[1]


def train(out):
    device = torch.device("cuda")
    tr = load(out, "train")
    f, q = tr["x"].to(device), tr["q"].to(device)
    # All training data use the first antithetic pair. Hold back the repeat.
    x = torch.cat((f, q[:, :, :1]), 2)
    clean = x[:1].expand_as(x)
    dims = (0, 1, 3, 4)
    stats = {
        k: (z.mean(dims, keepdim=True), z.std(dims, keepdim=True).clamp_min(1e-6))
        for k, z in (("clean", clean), ("pair", x))
    }
    features = {k: normalize(z, stats[k]) for k, z in (("clean", clean), ("pair", x))}
    normal = q[:1, :, :1].expand_as(q[:, :, :1])
    outputs = {"normal": normal, "attack": q[:, :, :1] - normal}
    start = time.monotonic()
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        net = Head()
        models = nn.ModuleDict({k: deepcopy(net) for k in METHODS}).to(device)
        opt = torch.optim.AdamW(models.parameters(), lr=0.002)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, STEPS, eta_min=0.0002
        )
        log = []
        for step in range(1, STEPS + 1):
            idx = torch.randint(x.shape[1], (12,), generator=rng)
            inputs = {k: v[:, idx].flatten(0, 1) for k, v in features.items()}
            targets = {k: v[:, idx].flatten(0, 1) for k, v in outputs.items()}
            losses = torch.stack(
                [
                    (models[k](masked(inputs[view], cols)) - targets[goal])
                    .square()
                    .mean()
                    for k, (cols, goal, view) in METHODS.items()
                ]
            )
            opt.zero_grad(set_to_none=True)
            losses.sum().backward()
            opt.step()
            scheduler.step()
            log.append(losses.detach())
            if step % 250 == 0:
                print(
                    seed,
                    step,
                    torch.stack(log[-100:]).mean(0).tolist(),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        assert torch.stack(log).isfinite().all()
        torch.save(
            dict(
                weights=models.cpu().state_dict(),
                stats={k: [v.cpu() for v in s] for k, s in stats.items()},
                seed=seed,
                loss=torch.stack(log).cpu(),
                methods=METHODS,
                settings=file_hash(out / "settings.json"),
            ),
            out / f"models_{seed}.pt",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    args = parser.parse_args()
    torch.set_num_threads(3)
    train(ROOT / args.trace / "spatial/structure_gap")
