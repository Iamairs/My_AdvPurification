"""Attribute stable clean first-step responses and inspect mean-preserving interventions."""

import argparse
import json
import torch
import torch.nn.functional as F

from advpur.common.config import ROOT
from fit_structure_gap import load, GROUPS, ALL, project
from probe_trajectory_information import rms
from summarize_trajectory_information import write


def cos(a, b):
    return F.cosine_similarity(a.flatten(1), b.flatten(1))


def coeffs(design, target, indices):
    x = design[list(indices)].flatten(1).double()
    y = target.flatten().double()
    return torch.linalg.solve(
        x @ x.T + (0.001 * x.shape[1]) * torch.eye(len(x), dtype=x.dtype), x @ y
    )


def applied(x, coef, indices):
    return torch.einsum("c,cnhw->nhw", coef.float(), x[list(indices)])[:, None]


def design(features, stats=None):
    a = (
        project(features.flatten(0, 1).unsqueeze(1))
        .reshape_as(features)
        .transpose(0, 1)
    )
    if stats is None:
        stats = a.flatten(1).std(1).view(-1, 1, 1, 1).clamp_min(1e-6)
    return a / stats, stats


def main(out):
    train = load(out, "train")
    test = load(out, "test")
    xt, scale = design(train["x"][0])
    x, _ = design(test["x"][0], scale)
    a, b = test["q"][0].split(1, 1)
    target = train["q"][0].mean(1, keepdim=True)
    ab = (a * b).mean().item()
    energy = ((a.square() + b.square()) * 0.5).mean().item()
    print(
        "repeat",
        cos(a, b).mean().item(),
        ab / energy,
        rms(a).mean().item(),
        rms(b).mean().item(),
    )
    models = {
        **GROUPS,
        "all": ALL,
        **{
            "without_" + k: tuple(j for j in ALL if j not in v)
            for k, v in GROUPS.items()
        },
    }
    results = dict(
        stable_fraction=ab / energy,
        repeat_cos=cos(a, b).mean().item(),
        models={},
        edits={},
        features={},
    )
    for k, idx in models.items():
        weight = coeffs(xt, target, idx)
        est = applied(x, weight, idx)
        stat = dict(
            stable_explained=1 - ((a - est) * (b - est)).mean().item() / ab,
            energy_explained=1
            - ((a - est).square() + (b - est).square()).mean().item() / (2 * energy),
            cosine=cos(est, a).mean().item(),
        )
        results["models"][k] = stat
        print(k, stat)
    # Stratify within each image by observed contrast; use independent repeats for energy.
    raw = test["x"][0]
    selectors = dict(
        bright=raw[:, 0],
        dark=-raw[:, 0],
        local_bright=raw[:, 4],
        local_dark=-raw[:, 4],
        contrast=raw[:, 5],
        texture=raw[:, 7],
        peak=raw[:, 10],
        trough=raw[:, 11],
        edge=raw[:, 8] + raw[:, 9],
        center=-raw[:, 14],
        border=raw[:, 14],
    )
    for name, field in selectors.items():
        top = field.flatten(1).topk(102, 1).indices
        pull = lambda v: v.flatten(1).gather(1, top)
        av, bv = pull(a), pull(b)
        stable = (av * bv).mean().item()
        stat = dict(
            signed_mean=((av + bv) / 2).mean().item(),
            stable_ratio=stable / ab,
            same_sign=((av * bv) > 0).float().mean().item(),
            rms=rms(av).mean().item(),
        )
        results["features"][name] = stat
        print(name, stat)
    rows = []
    for key, field in test["edits"]:
        if field != "response":
            continue
        edit = test["edits"][key, field]
        scores = dict(
            change=rms(edit - a),
            new_rms=rms(edit),
            old_rms=rms(a),
            # Dot against independent repeat avoids rewarding erasure of noise.
            stable_shift=((edit - a) * b).flatten(1).mean(1) / ab,
            **{f: test["edits"][key, f] for f in ("before", "broad", "mean_change")},
        )
        results["edits"][key] = {k: v.mean().item() for k, v in scores.items()}
        print(key, results["edits"][key])
        for i, sid in enumerate(test["ids"]):
            rows.append(
                dict(
                    sample=sid,
                    label=int(test["labels"][i]),
                    edit=key,
                    **{k: v[i].item() for k, v in scores.items()},
                )
            )
    write(out / "interventions.csv", rows)
    (out / "clean.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    args = p.parse_args()
    torch.set_num_threads(3)
    main(ROOT / args.trace / "spatial/structure_gap")
