from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from ..config import resolve_path
from ..artifacts import atomic_json, file_hash


def visualize(config, run):
    source = resolve_path(config["visualization"]["source_run"])
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    if metadata["method"] != config["method"]:
        raise ValueError("Visualization must stay in the source method's directory")
    groups = []
    for clean in sorted((source / "samples").glob("*/*__clean.png")):
        prefix = clean.name.removesuffix("__clean.png")
        paths = [clean, clean.with_name(prefix + "__adversarial.png"), clean.with_name(prefix + "__purified.png")]
        if not all(p.is_file() for p in paths):
            raise FileNotFoundError(f"Incomplete sample group: {clean}")
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(im.convert("RGB").copy())
        width, height = images[0].size
        canvas = Image.new("RGB", (width*3, height+22), "white")
        draw = ImageDraw.Draw(canvas)
        for i, (image, label) in enumerate(zip(images, ["Clean", "Adversarial", "Purified"])):
            canvas.paste(image, (width*i, 22))
            draw.text((width*i+4, 4), label, fill="black")
        destination = run.path / "samples" / clean.parent.name / (prefix + "__comparison.png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(destination)
        groups.append({"output": str(destination.relative_to(run.path)), "sources": [{"path": str(p), "sha256": file_hash(p)} for p in paths]})
    if not groups:
        raise ValueError("Source run has no saved sample groups; enable evaluation.save_samples")
    atomic_json(run.path / "metrics/visualization.json", groups)
    run.record("visualization", {"source_run": str(source), "count": len(groups)})
