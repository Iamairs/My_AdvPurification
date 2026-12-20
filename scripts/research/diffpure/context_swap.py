"""Audit how the frozen MSTAR classifier reacts to non-adversarial context changes."""

import argparse
import csv
import json
from pathlib import Path
import random

import torch

from advpur.common.config import ROOT
from advpur.common.data import make_dataset, source_manifest
from advpur.common.models.classifier import load_classifier
from context_scale_audit import spacings


def corners(x, size=24):
    h, w = x.shape[-2:]
    return [
        x[..., i : i + size, j : j + size] for i in (0, h - size) for j in (0, w - size)
    ]


def transplant(x, donor):
    out = x.clone()
    for i, (a, b) in enumerate(zip(corners(out), donor)):
        m = b.mean((-1, -2), keepdim=True)
        std = b.std((-1, -2), keepdim=True).clamp_min(1e-5)
        replacement = (b - m) / std * a.std((-1, -2), keepdim=True) + a.mean(
            (-1, -2), keepdim=True
        )
        strip = (torch.arange(24, dtype=x.dtype).flip(0) / 8).clamp(0, 1)
        blend = strip[:, None] * strip[None, :]
        if i >= 2:
            blend = blend.flip(0)
        if i % 2:
            blend = blend.flip(1)
        a.lerp_(replacement, blend)
    out.clamp_(0, 1)
    torch.testing.assert_close(
        out[..., 24:-24, 24:-24], x[..., 24:-24, 24:-24], atol=0, rtol=0
    )
    return out


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    args = parser.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    cfg = meta["config"]
    torch.set_num_threads(4)
    device = torch.device("cpu")
    classifier, ci = load_classifier(
        cfg["paths"]["base_classifier"], device, expected_classes=meta["classes"]
    )
    assert ci["sha256"] == meta["cache"]["classifier_sha256"]
    train = make_dataset(cfg, "train")
    test = make_dataset(cfg, "test")
    raw = Path(source_manifest(train)["raw_root"])
    raw_test = Path(source_manifest(test)["raw_root"])
    assert raw == raw_test
    donors = {}
    for i in range(len(train)):
        image, label, key = train[i]
        group = spacings(train.records[i], raw)
        donors.setdefault((group, label), []).append(
            (key, [c.clone() for c in corners(image)])
        )
    rng = random.Random(20261220)
    rows = []
    for first in range(0, len(test), 32):
        keys, labels, groups = [], [], []
        images = {
            k: []
            for k in [
                "original",
                "same_class",
                "other_class_same_scale",
                "different_scale",
            ]
        }
        picked = {k: [] for k in images}
        for i in range(first, min(first + 32, len(test))):
            center, label, key = test[i]
            group = spacings(test.records[i], raw)
            eligible = [
                pair for pair in donors if pair[0] == group and pair[1] != label
            ]
            if not eligible:
                continue
            assert (group, label) in donors
            choices = {
                "same_class": (group, label),
                "other_class_same_scale": rng.choice(eligible),
                "different_scale": rng.choice(
                    [pair for pair in donors if pair[0] != group and pair[1] != label]
                ),
            }
            keys.append(key)
            labels.append(label)
            groups.append(group)
            images["original"].append(center)
            picked["original"].append(key)
            for name, pair in choices.items():
                context, patches = rng.choice(donors[pair])
                images[name].append(transplant(center, patches))
                picked[name].append(context)
        if keys:
            for name, samples in images.items():
                pred = classifier(torch.stack(samples)).argmax(1).tolist()
                rows.extend(
                    dict(
                        sample=key,
                        before=meta["classes"][label],
                        spacing=group,
                        donor=donor,
                        method=name,
                        pred=meta["classes"][p],
                    )
                    for key, label, group, donor, p in zip(
                        keys, labels, groups, picked[name], pred
                    )
                )
    with (root / "spatial" / "corner_swap.csv").open(
        "w", encoding="utf8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows))


if __name__ == "__main__":
    main()
