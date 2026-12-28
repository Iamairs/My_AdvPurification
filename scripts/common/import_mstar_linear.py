"""Import the original MSTAR Linear release without converting pixels or replacing v3."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = "MSTAR_Linear_Bundle"
DEST = ROOT / "data" / "raw" / BUNDLE
RELEASE = "62d8b378b393103ccf5b3c044c3ec7287d15c83a63956ef1795fbccbf40fa947"
MANIFEST = "034cf965aac1d4fc45b21fc4c1e77961ba59d47664b94a53298a36fc6fc07e7e"
VERSION = "mstar_soc_linear_v1_20261214"
COUNTS = {"train": 2334, "val": 413, "test": 2425}
MODELS = {"resnet18", "mobilenet_v1", "vit_tiny_patch16", "vgg19"}


def digest(file: Path):
    h = sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate(bundle: Path):
    data = bundle / "data/mstar_soc"
    source = data / "conversion_manifest.json"
    if digest(source) != MANIFEST:
        raise ValueError("Unexpected MSTAR conversion manifest")
    info = json.loads(source.read_text(encoding="utf-8"))
    status = json.loads((data / "DATASET_STATUS.json").read_text(encoding="utf-8"))
    catalog = json.loads((bundle / "mstar_linear/catalog.json").read_text(encoding="utf-8"))
    if (info["dataset_version"] != VERSION or info["gray_representation"] != "linear_amplitude"
            or info["image_size"] != 128 or status["status"] != "ready"
            or status["conversion_manifest_sha256"] != MANIFEST or catalog["dataset_manifest_sha256"] != MANIFEST
            or any(catalog[k] != info[k] for k in ("class_names", "image_size", "dataset_version", "gray_representation"))
            or info["class_to_index"] != {v: i for i, v in enumerate(info["class_names"])}
            or len(info["class_names"]) != 10 or set(catalog["models"]) != MODELS):
        raise ValueError("Inconsistent MSTAR image, class or classifier metadata")
    seen = set()
    sizes = Counter()
    for row in info["records"]:
        key = PurePosixPath(row["output"])
        if (key in seen or len(key.parts) != 3 or key.parts[:2] != (row["model_split"], row["class"])
                or row["class"] not in info["class_to_index"] or row["model_split"] not in COUNTS):
            raise ValueError(f"Invalid or duplicate record {key}")
        file = data / key
        if not file.resolve().is_relative_to(data.resolve()) or digest(file) != row["png_sha256"]:
            raise ValueError(f"Changed image {key}")
        with Image.open(file) as img:
            img.load()
            if img.mode != "L" or img.format != "PNG" or img.size != (128, 128):
                raise ValueError(f"Wrong image format {key}")
        seen.add(key)
        sizes[row["model_split"]] += 1
    files = {PurePosixPath(f.relative_to(data).as_posix()) for f in data.rglob("*.png")}
    if sizes != COUNTS or info["counts"] != COUNTS or seen != files:
        raise ValueError("Missing, repeated or unexpected images")
    for name, model in catalog["models"].items():
        if digest(bundle / "mstar_linear/weights" / (name + ".pt")) != model["sha256"]:
            raise ValueError(f"Changed classifier {name}")
    return dict(dataset=VERSION, counts=dict(sizes), manifest_sha256=MANIFEST, classifiers=sorted(MODELS))


def install(archive: Path):
    if digest(archive) != RELEASE:
        raise ValueError(f"Expected the original MSTAR_Linear.zip ({RELEASE})")
    if DEST.exists():
        return validate(DEST)
    DEST.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(archive) as zipfile:
        # Preserve byte-level fingerprints, including CRLF in the original JSON files.
        entries = [(e, PurePosixPath(e.filename)) for e in zipfile.infolist() if not e.is_dir()]
        if len(entries) != 5183 or len({str(k).casefold() for _, k in entries}) != len(entries):
            raise ValueError("Unexpected file list")
        for e, k in entries:
            if (k.parts[0] != BUNDLE or ".." in k.parts or "\\" in e.filename or ":" in e.filename
                    or stat.S_ISLNK(e.external_attr >> 16)):
                raise ValueError(f"Unsafe bundle path {k}")
        for e, k in entries:
            out = DEST.parent / k
            if not out.resolve().is_relative_to(DEST.resolve()):
                raise ValueError(f"Unexpected output path {out}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.open(e) as src, out.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
    return validate(DEST)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, nargs="?", default=ROOT.parent / "MSTAR_Linear.zip")
    args = p.parse_args()
    print(json.dumps(install((ROOT / args.archive).resolve()), ensure_ascii=False, indent=2))
