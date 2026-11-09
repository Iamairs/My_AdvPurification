from pathlib import Path
import json
import numpy as np
from PIL import Image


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
