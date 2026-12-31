"""Frozen transfer of image fidelity only, with no assumed SAR radiometric calibration."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import random

import numpy as np
from PIL import Image
import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.config import resolve_path
from .....common.evaluation.arithmetic import evaluation_arithmetic
from ...reference_mechanism.image_measures import measures
from .. import readout
from . import fit, protocol as p

SPLITS = (("HRSID", "val"), ("SSDD", "test"))
SIZE = 128
SEED = 142130


def key(label):
    return hashlib.sha256(f"local-stats-external-v1/{label}".encode()).hexdigest()


def sample(root, name, split, count=100):
    """Choose one native-resolution crop containing an annotated center per source tile.

    Locations are used only for constructing a nonempty evaluation crop and auditing
    its center distribution. They never enter the network.
    """
    base = resolve_path(root)/name/"coco"/split
    manifest = base/"annotations"/(split+".json")
    content = p.read_json(manifest)
    boxes = defaultdict(list)
    for row in content["annotations"]:
        if not row.get("iscrowd", False) and row["area"] > 0:
            boxes[row["image_id"]].append(row["bbox"])
    crops, records = [], []
    for image in sorted(content["images"], key=lambda e: key(name+"/"+e["file_name"])):
        marks = boxes[image["id"]]
        if not marks or min(image["width"], image["height"]) < SIZE:
            continue
        rng = random.Random(key("crop/"+name+"/"+image["file_name"]))
        x, y, w, h = rng.choice(marks)
        cx, cy = int(x+w/2), int(y+h/2)
        def origin(c, n):
            return rng.randint(max(0, c-SIZE+1), min(c, n-SIZE))
        left, top = origin(cx, image["width"]), origin(cy, image["height"])
        path = base/"images"/image["file_name"]
        with Image.open(path) as src:
            if src.size != (image["width"], image["height"]):
                raise ValueError("Mismatched image dimensions")
            crop = src.crop((left, top, left+SIZE, top+SIZE)).convert("L")
            pixels = np.asarray(crop).copy()
        crops.append(torch.from_numpy(pixels)[None].float()/255)
        records.append(dict(tile=image["file_name"], sha256=file_hash(path), left=left, top=top,
                            offset_x=cx-left, offset_y=cy-top))
        if len(crops) == count:
            break
    if len({r["tile"] for r in records}) != count:
        raise ValueError("Need distinct source tiles")
    return torch.stack(crops), dict(dataset=name, split=split, manifest=file_hash(manifest),
                                   n=count, size=SIZE, crops=records)


def tile_stats(x):
    windows = torch.nn.functional.pixel_unshuffle(x*255, 8)
    levels = windows.mean(1)
    scales = windows.std(1, correction=0)
    q = levels.flatten().quantile(torch.tensor([.25, .75]))
    return dict(mean_gray=float(x.mean()*255), dark_sd=float(scales[levels <= q[0]].median()),
                bright_sd=float(scales[levels >= q[1]].median()))


def sources(root):
    for name, split in SPLITS:
        x, meta = sample(root, name, split)
        rng = torch.Generator().manual_seed(SEED)
        delta = (torch.randint(2, x.shape, generator=rng)*2-1)*8/255
        shifted = (x+delta).clamp(0, 1)
        meta.update(**tile_stats(x), clean=p.tensor_digest([x]), sign=p.tensor_digest([shifted]),
                    off_center=sum(max(abs(r["offset_x"]-63.5), abs(r["offset_y"]-63.5)) >= 32
                                   for r in meta["crops"]))
        yield name, x, shifted, meta


@torch.no_grad()
def run(cfg, data, device, root, variants, level):
    batch = cfg["local_preconditioning"]["eval_batch"]
    all_sets = list(sources(root))
    out = p.folder(cfg)/"external"
    with evaluation_arithmetic("strict_fp32") as policy:
        for method in variants:
            model = None if method == "raw" else fit.load(cfg, data, method, device)
            for j, (name, original, noisy, meta) in enumerate(all_sets):
                seed = SEED+1000*(1+j)
                field = readout.fields(original, seed, 48, device)
                for kind, inputs in (("clean", original), ("random_sign", noisy)):
                    target = out/f"{name}_{kind}_{method}_{level}.json"
                    identity = dict(seed=seed, method=method, level=level, meta=json_hash(meta),
                                    condition=kind, arithmetic=policy, eval_code=file_hash(__file__),
                                    model=p.tensor_digest(model.state_dict().values()) if model else None)
                    if target.exists():
                        if p.read_json(target)["identity"] != identity:
                            raise ValueError("External validation identity changed")
                        continue
                    scores = defaultdict(list)
                    for i in range(0, len(original), batch):
                        s = slice(i, i+batch)
                        a, y, z = (v[s].to(device) for v in (original, inputs, field))
                        restored = model(y, z, level) if model else y
                        for k, vals in measures(restored, a).items():
                            scores[k].extend(vals.tolist())
                    atomic_json(target, dict(identity=identity, metrics=scores))
                    print(name, kind, method, level, {k: round(float(np.mean(v)), 5) for k, v in scores.items()},
                          flush=True)
            del model
        atomic_json(out/"protocol.json", {name: m for name, _, _, m in all_sets})
