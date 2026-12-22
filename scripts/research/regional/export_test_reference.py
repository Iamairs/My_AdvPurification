"""Read-only offline structure reference for reporting. Never used for routing."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT, resolve_path
from advpur.common.data import make_dataset

sys.path.insert(0, str(ROOT))
from scripts.diffpure.build_asc_labels import export_one


def main():
    cfg = config()
    settings = cfg["regional_metrics"]
    ds = make_dataset(cfg, "test")
    base = resolve_path(settings["training_labels"]) / "manifest.json"
    manifest = json.loads(base.read_text(encoding="utf8"))
    recipe = manifest["recipe"]
    if (
        len(ds) != ds.full_count
        or ds.manifest_sha256 != manifest["source_manifest_sha256"]
        or recipe["method"] != "relax"
        or recipe["count"] != 24
        or recipe["coordinates"] != "V3_display_xy"
    ):
        raise ValueError("Different test data or recipe")
    for name, digest in recipe["extractor_sha256"].items():
        if file_hash(ROOT / "asc_extraction" / name) != digest:
            raise ValueError(f"Updated RELAX source: {name}")
    raw = resolve_path(settings["raw"])
    out = resolve_path(settings["test_labels"])
    recipe["raw_root"] = str(raw)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists() or out == base.parent:
        raise FileExistsError(out)
    rows = []
    with ProcessPoolExecutor(max_workers=settings["workers"]) as pool:
        for row in pool.map(
            export_one,
            ds.records,
            repeat(ds.root),
            repeat(raw),
            repeat(out),
            repeat(recipe),
        ):
            rows.append(row)
            if len(rows) % 100 == 0 or len(rows) == len(ds):
                print(len(rows), len(ds), flush=True)
    manifest.update(
        records=rows, usage="test_metrics_only", reference_recipe_sha256=file_hash(base)
    )
    tmp = out / "manifest.pending"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(out / "manifest.json")


if __name__ == "__main__":
    main()
