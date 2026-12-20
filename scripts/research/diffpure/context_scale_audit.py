"""Measure class and chip-scale cues in grayscale background corners."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
from PIL import Image
import re

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from advpur.common.config import ROOT
from advpur.common.data import make_dataset, source_manifest


def spacings(record, root):
    with (root / record["source"]).open("rb") as source:
        header = (
            source.read(4096)
            .split(b"[EndofPhoenixHeader]", 1)[0]
            .decode("ascii", errors="replace")
        )
    raw_spacing = []
    for key in ("RangePixelSpacing", "CrossRangePixelSpacing"):
        match = re.search(rf"^{key}=\s*([\d.]+)", header, re.MULTILINE)
        if match is None:
            raise ValueError(f"Missing {key} for {record['source']}")
        raw_spacing.append(float(match[1]))
    assert all(s > 0 for s in raw_spacing)
    # Area-equivalent display spacing is independent of which axis was transposed.
    factor = math.sqrt(math.prod(raw_spacing) * record["rows"] * record["cols"]) / 128
    return int(round(factor * 1000))


def corner_features(x):
    size = 24
    h, w = x.shape[-2:]
    corners = torch.stack(
        [
            x[..., i : i + size, j : j + size]
            for i in (0, h - size)
            for j in (0, w - size)
        ],
        dim=1,
    )
    mean = corners.mean(dim=(-1, -2), keepdim=True)
    std = corners.std(dim=(-1, -2), keepdim=True)
    standardized = (corners - mean) / std.clamp_min(1e-5)
    corr = []
    for lag in range(1, 9):
        corr.append(
            (standardized[..., lag:, :] * standardized[..., :-lag, :]).mean(
                (1, 2, 3, 4)
            )
        )
        corr.append(
            (standardized[..., :, lag:] * standardized[..., :, :-lag]).mean(
                (1, 2, 3, 4)
            )
        )
    return torch.stack(corr, dim=1)


def load_part(cfg, split, native):
    data = make_dataset(cfg, split)
    manifest = source_manifest(data)
    raw = Path(manifest["raw_root"])
    if native:
        decoder_path = (
            ROOT / cfg["paths"]["advdetect"] / "src/advdetect/datasets/phoenix.py"
        )
        spec = spec_from_file_location("_context_phoenix", decoder_path)
        decoder = module_from_spec(spec)
        spec.loader.exec_module(decoder)
        lo, hi = manifest["display_clip_amplitude"]
        assert lo == 0 and manifest["gray_representation"] == "sqrt_amplitude"
    features = []
    scale = []
    labels = []
    ids = []
    for i in range(0, len(data), 32):
        j = range(i, min(i + 32, len(data)))
        x, y, sid = zip(*(data[k] for k in j))
        if not native:
            features.append(corner_features(torch.stack(x)).numpy())
        for k, key, label, stored in zip(j, sid, y, x):
            assert data.records[k]["output"] == key
            record = data.records[k]
            if native:
                amplitude = decoder.read_display_amplitude(raw / record["source"])
                quantized = np.rint(
                    np.sqrt(np.clip(amplitude / hi, 0, 1)) * 255
                ).astype(np.uint8)
                assert quantized.shape == (
                    record["display_rows"],
                    record["display_cols"],
                )
                # Confirm the only change is removing the LANCZOS resize, exactly.
                raster = np.asarray(
                    Image.fromarray(quantized).resize(
                        (128, 128), Image.Resampling.LANCZOS
                    )
                )
                assert np.array_equal(
                    raster, (stored[0] * 255).round().numpy().astype(np.uint8)
                ), key
                x_native = torch.from_numpy(quantized.copy()).float()[None, None] / 255
                features.append(corner_features(x_native).numpy())
            scale.append(spacings(record, raw))
            ids.append(key)
            labels.append(label)
    return (
        ids,
        np.concatenate(features),
        np.array(scale),
        np.array(labels),
        data.classes,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument(
        "--native",
        action="store_true",
        help="Read native unresized radar magnitude and apply the same display mapping.",
    )
    args = p.parse_args()
    root = ROOT / args.trace
    meta = json.loads((root / "metadata.json").read_text(encoding="utf8"))
    config = meta["config"]
    torch.set_num_threads(3)
    trainid, train_x, train_scales, train_labels, classes = load_part(
        config, "train", args.native
    )
    testid, test_x, test_scales, test_labels, test_classes = load_part(
        config, "test", args.native
    )
    assert classes == test_classes and not set(trainid).intersection(testid)
    assert np.isfinite(train_x).all() and np.isfinite(test_x).all()
    predictions = {}
    summary = {
        "train": len(trainid),
        "test": len(testid),
        "corner_size": 24,
        "lags": list(range(1, 9)),
    }
    for name, tr, te in [
        ("scale", train_scales, test_scales),
        ("class", train_labels, test_labels),
    ]:
        model = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=20261220)
        )
        model.fit(train_x, tr)
        prediction = model.predict(test_x)
        predictions[name] = prediction
        common = Counter(tr).most_common(1)[0][0]
        summary[name] = dict(
            correct=int((prediction == te).sum()),
            majority=int((te == common).sum()),
            per_group={
                str(group): [
                    int(((te == group) & (prediction == te)).sum()),
                    int((te == group).sum()),
                ]
                for group in sorted(set(te))
            },
        )
    summary["test_scale_by_class"] = {
        name: {
            str(k): int(n) for k, n in Counter(test_scales[test_labels == i]).items()
        }
        for i, name in enumerate(classes)
    }
    out = root / "spatial"
    summary["native_resolution"] = args.native
    tag = "context_scale_native" if args.native else "context_scale"
    (out / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    with (out / f"{tag}_predictions.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["sample", "original_spacing_mm", "pred_spacing_mm", "class", "pred_class"]
        )
        for sid, actual, pred, k, l in zip(
            testid, test_scales, predictions["scale"], test_labels, predictions["class"]
        ):
            w.writerow([sid, actual, pred, classes[k], classes[l]])
    print(summary)


if __name__ == "__main__":
    main()
