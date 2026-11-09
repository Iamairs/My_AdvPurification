from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from torch import nn


def tiny_rgb_classifier(num_classes=2):
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Tanh(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, num_classes))


def make_rgb_folder(root, size=16):
    rng = np.random.default_rng(42)
    for split in ('train', 'val', 'test'):
        for name in ('class_a', 'class_b'):
            directory = root/split/name
            directory.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)).save(directory/'sample.png')


def make_mstar(root: Path):
    records = []
    classes = ["class_a", "class_b"]
    for split in ["train", "val", "test"]:
        for c in classes:
            for i in range(2):
                relative = f"{split}/{c}/sample{i}.png"
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((16, 16), 40 + 40*i + (c=="class_b")*30, dtype=np.uint8)).save(path)
                records.append({"output": relative, "class": c, "model_split": split})
    manifest = {"class_names": classes, "class_to_index": {c:i for i,c in enumerate(classes)},
                "display_clip_db": [-50, -10], "records": records}
    (root / "conversion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest
