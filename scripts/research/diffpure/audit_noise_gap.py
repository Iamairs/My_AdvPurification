"""Test if real noise gaps identify edits, and measure the role of spatial alignment."""

import argparse
import json

import torch
from torch import nn
import torch.nn.functional as F

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT
from fit_noise_gap import COLUMNS, assemble, channels, normalize, observations, protocol
from probe_trajectory_information import Probe, SEEDS, long, rms
from summarize_trajectory_information import write


def project_coarse(tensor):
    return long(
        F.interpolate(tensor, scale_factor=4, mode="bilinear", align_corners=False)
    )


def direction(signal, truth):
    peak = truth.abs().flatten(1).topk(1638, 1).indices
    signed = signal.flatten(1).gather(1, peak) * truth.flatten(1).gather(1, peak).sign()
    return signed


def measurements(p, t, raw, ref, normal):
    # ref is never a network input. Only diagnostics below use privileged pairs.
    signed = direction(p, t)
    thresh = ref.abs().flatten(1).kthvalue(15565, 1).values[:, None]
    return dict(
        error=rms(p - t),
        magnitude=rms(p),
        cosine=F.cosine_similarity(p.flatten(1), t.flatten(1)),
        raw_cos=F.cosine_similarity(p.flatten(1), raw.flatten(1)),
        raw_sign=(direction(p, raw) > 0).float().mean(1),
        sign=(signed > 0).float().mean(1),
        hit=(signed > thresh).float().mean(1),
        normal=rms(p.flatten(1).gather(1, normal)),
        paired_mag=rms(p - ref),
        paired_cos=F.cosine_similarity((p - ref).flatten(1), t.flatten(1)),
        paired_raw_cos=F.cosine_similarity((p - ref).flatten(1), raw.flatten(1)),
        ref_cos=F.cosine_similarity(p.flatten(1), ref.flatten(1)),
    )


def score(data, estimates, split, seed, key, normal):
    rows = []
    for i, source in enumerate(data["names"]):
        stats = measurements(
            estimates[i], data["target"][i], data["raw"][i], estimates[0], normal
        )
        vals = torch.stack(list(stats.values()), 1).tolist()
        for j, sid in enumerate(data["ids"]):
            rows.append(
                dict(
                    split=split,
                    source=source,
                    seed=seed,
                    sample=sid,
                    label=int(data["labels"][0, j]),
                    method=key,
                    **dict(zip(stats, vals[j])),
                )
            )
    return rows


def infer(net, inputs, device):
    net = net.eval().to(device)
    return torch.cat(
        [net(batch.to(device)).cpu() for batch in inputs.flatten(0, 1).split(32)]
    ).view(*inputs.shape[:2], 1, 128, 128)


def predict(data, out, seed, device):
    prior = out.parent / "trajectory_information"
    old = torch.load(prior / f"probe_{seed}.pt", weights_only=True)
    new = torch.load(out / f"fit_{seed}.pt", weights_only=True)
    assert old["protocol"] == file_hash(prior / "protocol.json")
    assert (
        new["protocol"] == file_hash(out / "replay.json") and new["columns"] == COLUMNS
    )
    orig = nn.ModuleDict({k: Probe() for k in old["masks"]})
    orig.load_state_dict(old["weights"])
    values = (data["features"] - old["mean"]) / old["std"]
    for k in ("A", "B", "D"):
        inputs = values * torch.tensor(old["masks"][k]).view(1, 1, -1, 1, 1)
        yield k, infer(orig[k], inputs, device)
    # Frozen D: replace only the noise side channel. The image and DDIM trace stay fixed.
    for key, shift in [("wrong_at_test", None), ("shift1", 1), ("shift4", 4)]:
        inputs = inputs.clone()
        n = values[:, :, 2:3]
        inputs[:, :, 2:3] = n.roll(1, 1) if shift is None else n.roll(shift, -1)
        yield key, infer(orig["D"], inputs, device)
    values, _ = channels(data, new["kernels"])
    norm, _ = normalize(values, new["stats"])
    nets = nn.ModuleDict({k: Probe() for k in COLUMNS})
    nets.load_state_dict(new["weights"])
    for key, cols in COLUMNS.items():
        yield key, infer(nets[key], assemble(norm, cols), device)


def clean_noise_stats(feats):
    stats = {}
    for name, k in (("edit", "filtered"), ("gap", "filtered_gap")):
        orig = feats[name][0]
        filtered = feats[k][0]
        wrong = orig - (orig - filtered).roll(1, 0)
        stats[name] = {}
        for space, op in (("blocks", lambda x: x), ("long", project_coarse)):
            base = op(orig)
            noise = op(feats["noise"][0])
            corrected = op(filtered)

            def cos(x, y):
                return F.cosine_similarity(x.flatten(1), y.flatten(1)).mean().item()

            stats[name][space] = dict(
                rms_before=255 * rms(base).mean().item(),
                rms_after=255 * rms(corrected).mean().item(),
                explained=(1 - corrected.square().mean() / base.square().mean()).item(),
                wrong_explained=(
                    1 - op(wrong).square().mean() / base.square().mean()
                ).item(),
                corr=cos(base, noise),
                remaining_corr=cos(corrected, noise),
            )
    return stats


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    args = parser.parse_args()
    torch.set_num_threads(3)
    out = ROOT / args.trace / "spatial/noise_gap"
    proto, replay = protocol(out)
    assert set(proto["train"]["ids"]).isdisjoint(proto["test"]["ids"])
    device = torch.device("cuda")
    rows = []
    payload = torch.load(out / "fit_61.pt", weights_only=True)
    stats = {}
    for split in ("val", "test"):
        data = observations(out, split)
        normal = (
            project_coarse(data["features"][0, :, :1])
            .abs()
            .flatten(1)
            .topk(1638, 1)
            .indices
        )
        feats, _ = channels(data, payload["kernels"])
        stats[split] = clean_noise_stats(feats)
        for key, field in [
            ("raw_gap", data["gap"]),
            ("known_noise", data["scale"] * data["noise"][None].expand_as(data["gap"])),
        ]:
            values = 255 * long(field.flatten(0, 1)).view_as(field)
            rows.extend(score(data, values, split, 0, key, normal))
        for key in ("filtered_gap", "filtered", "edit"):
            values = 255 * project_coarse(feats[key].flatten(0, 1)).view_as(
                data["target"]
            )
            rows.extend(
                score(
                    data,
                    -values if key in ("edit", "filtered") else values,
                    split,
                    0,
                    "direct_" + key,
                    normal,
                )
            )
        print(split, stats[split], flush=True)
        for seed in SEEDS:
            for key, est in predict(data, out, seed, device):
                rows.extend(score(data, est, split, seed, key, normal))
            print(split, seed, len(rows), flush=True)
    stats["kernels"] = {k: v.squeeze().tolist() for k, v in payload["kernels"].items()}
    stats["weights"] = {str(s): file_hash(out / f"fit_{s}.pt") for s in SEEDS}
    stats["parent_weights"] = {
        str(s): file_hash(out.parent / "trajectory_information" / f"probe_{s}.pt")
        for s in SEEDS
    }
    write(out / "scores.csv", rows)
    (out / "noise_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
