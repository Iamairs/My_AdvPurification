"""Replay fixed corrections on paired SDE outputs and measure clean structure and labels."""

import argparse
import csv
import json

import torch

from advpur.common.config import ROOT
from advpur.common.models.classifier import load_classifier
from advpur.research.diffpure.bias import box
from advpur.research.diffpure.contrast_weight import contrast_confidence, edit_variants

from decompose_bias import saved
from eval_bias import load_models


def energy(tensor):
    return tensor.square().flatten(1).sum(1)


def output_variants(observed, purified, model):
    confidence = contrast_confidence(observed)
    yield "base", purified.clamp(0, 1)
    edits = edit_variants(2 * model(observed), confidence)
    for name, edit in edits.items():
        yield name, (purified - edit).clamp(0, 1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("tag")
    args = parser.parse_args()
    root = ROOT / args.trace
    tag = args.tag
    records = root / "spatial" / tag
    protocol = json.loads((records / "protocol.json").read_text(encoding="utf8"))
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    assert protocol["sampling"]["sampler"] == "sde"
    device = torch.device("cpu")
    torch.set_num_threads(3)
    classifier, ci = load_classifier(
        meta["config"]["paths"]["base_classifier"],
        device,
        expected_classes=meta["classes"],
    )
    assert ci["sha256"] == protocol["classifier"]
    model = load_models(root, device, include_mixed=True)["anchor_mean"]
    rows = []
    observed_ids = set()
    for start in range(0, protocol["n"], 10):
        ids, original, pristine = saved(root, tag, start, "clean")
        assert not observed_ids.intersection(ids)
        observed_ids.update(ids)
        labels = torch.tensor([meta["classes"].index(sid.split("/")[1]) for sid in ids])
        orig_contrast = box(original, 5) - box(original, 17)
        stable = orig_contrast.abs() >= 24 / 255
        clean_outputs = dict(output_variants(original, pristine, model))
        for input_name in ("clean", "pgd", "autoattack"):
            if input_name == "clean":
                observed, purified = original, pristine
                outputs = clean_outputs.items()
            else:
                other, observed, purified = saved(root, tag, start, input_name)
                assert ids == other
                outputs = output_variants(observed, purified, model)
            coverage = contrast_confidence(observed).mean((1, 2, 3))
            for method, output in outputs:
                contrast = box(output, 5) - box(output, 17)
                errors = (contrast - orig_contrast) * stable
                changed = output - purified.clamp(0, 1)
                pred = classifier(output).argmax(1)
                stat = {
                    "count_stable": stable.flatten(1).sum(1),
                    "edit_sq": energy(changed),
                    "error_contrast_sq": energy(errors),
                    "flip_stable": ((contrast * orig_contrast <= 0) & stable)
                    .flatten(1)
                    .sum(1),
                    "residual_sq": energy(box(output - clean_outputs[method], 9)),
                    "weight_mean": coverage,
                }
                for j, sid in enumerate(ids):
                    rows.append(
                        dict(
                            sample=sid,
                            source=input_name,
                            method=method,
                            label=labels[j].item(),
                            pred=pred[j].item(),
                            **{k: v[j].item() for k, v in stat.items()},
                        )
                    )
    assert len(observed_ids) == protocol["n"]
    with (root / "spatial" / f"{tag}_contrast_weight.csv").open(
        "w", encoding="utf8", newline=""
    ) as report:
        writer = csv.DictWriter(report, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
