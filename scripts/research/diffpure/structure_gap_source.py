"""Controlled validation: same clean images, PGD-10 initialization and noise, two models."""

import argparse
import json
import torch
from torch import nn
import torch.nn.functional as F

from advpur.common.config import ROOT
from advpur.common.artifacts import file_hash
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import load_diffusion
from advpur.common.attacks.pgd import pgd_eot
from collect_noise_gap import gap
from fit_structure_gap import METHODS, SEEDS, Head, describe, long, load, project
from score_structure_gap import infer, metrics
from summarize_trajectory_information import write


@torch.no_grad()
def main(root, pairs, old):
    out = root / "spatial/structure_gap"
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    cfg = meta["config"]
    settings = json.loads((out / "settings.json").read_text(encoding="utf8"))
    recipe = json.loads((pairs / "manifest.json").read_text(encoding="utf8"))["recipe"]
    dev = torch.device("cuda")
    cls1, ci1 = load_classifier(old, dev, expected_classes=meta["classes"])
    cls2, ci2 = load_classifier(
        cfg["paths"]["base_classifier"], dev, expected_classes=meta["classes"]
    )
    assert ci1["sha256"] == recipe["attack_classifier"]["sha256"]
    assert ci2["sha256"] == meta["cache"]["classifier_sha256"]
    model, process, info = load_diffusion(cfg, dev)
    assert info["sha256"] == settings["parent"]["ema"]
    val = load(out, "val")
    rows = []
    groups = []
    for j in range(0, 100, 10):
        fn = f"val_{j:03d}.pt"
        source = out.parent / "trajectory_information" / fn
        data = torch.load(source, weights_only=True)
        cache = torch.load(out.parent / "noise_gap" / fn, weights_only=True)
        assert cache["source"] == file_hash(source)
        n = cache["noise"].to(dev)
        x = data["views"]["clean"]["x"].to(dev)
        t = torch.full((len(n),), 179, device=dev, dtype=torch.long)
        y = data["labels"].to(dev)
        images = [x]
        qs = [val["q"][0, j : j + 10, :1].to(dev)]
        for classifier in (cls1, cls2):
            torch.manual_seed(meta["seed"] + j)
            v = pgd_eot(classifier, x, y, recipe["attack"])
            assert (v - x).abs().max() <= 8 / 255 + 2e-6
            images.append(v)

            def response(noise):
                state = process.q_sample(2 * v - 1, t, noise=noise)
                return gap(
                    v, state, noise, model(state, t)[:, :1], settings["parent"]["alpha"]
                )[0]

            qs.append(255 * F.avg_pool2d(long((response(n) + response(-n)) * 0.5), 4))
        feats = describe(torch.cat(images)).view(3, 10, 16, 32, 32)
        raw = 255 * F.avg_pool2d(
            long(torch.cat(images) - x.repeat(3, 1, 1, 1)), 4
        ).view(3, 10, 1, 32, 32)
        groups.append((feats.cpu(), torch.stack(qs).cpu(), raw.cpu()))
    f, q, raw = [torch.cat(v, 1) for v in zip(*groups)]
    texture_change = (f[:, :, 7] - f[:1, :, 7]).flatten(2)
    level_change = (f[:, :, 0] - f[:1, :, 0]).flatten(2)
    align = F.cosine_similarity(texture_change, level_change, dim=2)
    peak = project(f[0, :, :1]).abs().flatten(1).topk(102, 1).indices
    for seed in SEEDS:
        ck = torch.load(out / f"models_{seed}.pt", weights_only=True)
        assert ck["settings"] == file_hash(out / "settings.json")
        nets = nn.ModuleDict({k: Head() for k in METHODS}).to(dev).eval()
        nets.load_state_dict(ck["weights"])
        for key in (
            "unchanged",
            "structure_clean",
            "level_q",
            "structure_q",
            "texture_q",
        ):
            if key == "unchanged":
                est = q
            else:
                cols, goal, view = METHODS[key]
                est = infer(nets[key], cols, f, q, ck["stats"][view], goal, dev)
            if key == "structure_q" and seed == 61:
                torch.save(
                    dict(
                        sid=val["ids"][0],
                        level=f[:, 0, 0],
                        q=q[:, 0, 0],
                        pred=est[:, 0, 0],
                    ),
                    out / "source_example.pt",
                )
            cut = torch.quantile(est[0].abs(), 0.95)
            for j, sid in enumerate(val["ids"]):
                stats = metrics(
                    est[:, j],
                    est[:1, j],
                    q[:, j],
                    raw[:, j],
                    peak[j : j + 1].expand(3, -1),
                    cut,
                )
                for i, k in enumerate(("clean", "old", "new")):
                    rows.append(
                        dict(
                            sample=sid,
                            label=int(val["labels"][j]),
                            seed=seed,
                            source=k,
                            method=key,
                            align=align[i, j].item(),
                            **{k: v[i].item() for k, v in stats.items()},
                        )
                    )
    write(out / "source.csv", rows)
    (out / "source.json").write_text(
        json.dumps(
            dict(
                old=ci1["sha256"],
                new=ci2["sha256"],
                attack=recipe["attack"],
                seed=meta["seed"],
                batch=10,
            ),
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--pairs", required=True)
    p.add_argument("--old", required=True)
    args = p.parse_args()
    torch.set_num_threads(3)
    main(ROOT / args.trace, ROOT / args.pairs, args.old)
