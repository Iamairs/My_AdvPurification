"""Control random and image-dependent variation of the first unbounded residual."""

import argparse
import json

import torch
import torch.nn.functional as F

from advpur.common.config import ROOT
from advpur.common.models.diffusion import load_diffusion
from advpur.common.artifacts import file_hash
from probe_trajectory_information import long, rms
from fit_noise_gap import protocol
from collect_noise_gap import gap
from audit_noise_gap import direction
from summarize_trajectory_information import write


def stats(signal, target, clean, high, independent, shape):
    signed = direction(signal, target)
    limit = clean.abs().flatten(1).kthvalue(15565, 1).values[:, None]
    # Same locations on the clean route. No per-image threshold for this diagnostic.
    delta = signal.abs() - clean.abs()
    top = target.abs().flatten(1).topk(1638, 1).indices
    flat = signal.flatten(1)
    cos = lambda u: F.cosine_similarity(flat, u.flatten(1))
    # Stratify using the original clean long-wave pattern, not a target mask.
    strong = torch.zeros_like(flat, dtype=torch.bool).scatter_(1, high, True)
    clean_fp = clean.abs().flatten(1) > limit
    strong_at_top = strong.gather(1, top)
    hit = signed > limit

    def rate(a, b):
        return (a & b).sum(1) / b.sum(1).clamp_min(1)

    return dict(
        mag=rms(signal),
        true_rms=rms(target),
        cos=cos(target),
        sign=(signed > 0).float().mean(1),
        hit=(signed > limit).float().mean(1),
        pair_rank=(delta.flatten(1).gather(1, top) > 0).float().mean(1),
        peak_rms=rms(flat.gather(1, high)),
        shape_cos=cos(shape),
        repeat_cos=cos(independent),
        pair_response=rms(signal - clean),
        fp_strong=rate(clean_fp, strong),
        fp_rest=rate(clean_fp, ~strong),
        n_strong=strong_at_top.sum(1),
        n_hit_strong=(strong_at_top & hit).sum(1),
        n_hit_rest=((~strong_at_top) & hit).sum(1),
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    root = ROOT / args.trace
    out = root / "spatial/noise_gap"
    proto, replay = protocol(out)
    cfg = json.loads((root / "metadata.json").read_text(encoding="utf8"))["config"]
    torch.set_num_threads(3)
    device = torch.device("cuda")
    model, process, info = load_diffusion(cfg, device)
    assert info["sha256"] == replay["ema"]
    rng = torch.Generator(device=device).manual_seed(973)
    rows = []
    for j in range(0, len(proto["test"]["ids"]), 10):
        path = out / f"test_{j:03d}.pt"
        parent = out.parent / "trajectory_information" / path.name
        data = torch.load(parent, weights_only=True)
        cached = torch.load(path, weights_only=True)
        assert cached["source"] == file_hash(parent) and data["ids"] == cached["ids"]
        n = cached["noise"].to(device)
        independent = torch.randn(n.shape, device=device, generator=rng)
        t = torch.full((len(n),), 179, device=device, dtype=torch.long)
        x = data["views"]["clean"]["x"].to(device)
        shape = long(x)
        high = shape.abs().flatten(1).topk(1638, 1).indices
        for source in ("clean", "pgd", "autoattack"):
            y = data["views"][source]["x"].to(device)
            truth = 255 * long(y - x)

            def read(noise):
                state = process.q_sample(y * 2 - 1, t, noise=noise)
                return 255 * long(
                    gap(y, state, noise, model(state, t)[:, :1], replay["alpha"])[0]
                )

            orig = 255 * long(cached["gap"][source].to(device))
            other = read(independent)
            neg = read(-n)
            signals = dict(
                single=orig,
                independent=(orig + other) / 2,
                opposite=(orig + neg) / 2,
                changing_part=(orig - neg) / 2,
            )
            if source == "clean":
                refs = signals
            if j == 0:
                torch.save(
                    dict(
                        signals={k: v.cpu() for k, v in signals.items()},
                        truth=truth.cpu(),
                        ids=data["ids"],
                    ),
                    out / f"example_{source}.pt",
                )
            for name, v in signals.items():
                scores = stats(v, truth, refs[name], high, other, shape)
                vals = torch.stack(list(scores.values()), 1).tolist()
                for i, sid in enumerate(data["ids"]):
                    rows.append(
                        dict(
                            source=source,
                            method=name,
                            sample=sid,
                            label=int(data["labels"][i]),
                            **dict(zip(scores, vals[i])),
                        )
                    )
    write(out / "repeat.csv", rows)
    print(len(rows))


if __name__ == "__main__":
    main()
