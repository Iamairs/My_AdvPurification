"""Decode original clean Phoenix planes for independent, evaluation-only spatial measurements."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch

import study as s
import catalog
from advpur.research.diffpure.shared_restore import structure

ROOT = s.ROOT/"reference_masks"


def tag(spec, split):
    return dict(split=split, data=spec["splits"][split], manifest=spec["classifier"]["dataset_manifest_sha256"],
                code=s.signatures(__file__, catalog.__file__, structure.__file__), plane="big-endian float32",
                fraction=.02, grid=128)


def get(spec, split, ids):
    data = s.load(ROOT/f"{split}.pt", [s.json_hash(tag(spec, split))])
    if len(set(ids)) != len(ids) or set(data["ids"]) != set(ids):
        raise ValueError("Wrong clean reference samples")
    lookup = {name: i for i, name in enumerate(data["ids"])}
    return data["support"][[lookup[sid] for sid in ids]]


def run(spec, split):
    dataset = s.paths.split(spec, split)
    manifest = s.read(dataset.manifest_path)
    low, upper = manifest["display_clip_amplitude"]
    if low != 0 or manifest["gray_representation"] != "sqrt_amplitude":
        raise ValueError("Unexpected image data")
    masks, table = [], []
    rng = np.random.default_rng(42691)
    for i, ref in enumerate(dataset.records):
        binary = (s.paths.RAW/ref["source"]).read_bytes()
        if hashlib.sha256(binary).hexdigest() != ref["source_sha256"]:
            raise ValueError("Phoenix chip hash mismatch")
        header = catalog.header(binary)
        with Image.open(dataset.root/ref["output"]) as image:
            if not np.array_equal(np.array(image), catalog.image(binary, header, upper)):
                raise ValueError("Clean reference does not match the stored PNG")
        h, w = int(header["NumberOfRows"]), int(header["NumberOfColumns"])
        start = int(header["PhoenixHeaderLength"])+int(header["native_header_length"])
        planes = np.frombuffer(binary, dtype=">f4", offset=start).reshape(2, h, w).astype(np.float32)
        a, phi = planes.transpose(0, 2, 1)
        support, f = structure.support_mask(a, phi)
        shuffled = rng.permutation(phi.ravel()).reshape(phi.shape)
        artificial, f0 = structure.support_mask(a, shuffled)
        overlap = float((support & artificial).sum()/(support | artificial).sum())
        if i == 0:
            # Only for a numerical check. No metadata or auxiliary inputs enter the inference.
            np.testing.assert_allclose(structure.subband_strength(a, phi)[0],
                                       structure.subband_strength(a, np.mod(phi.astype(float)+.7, 2*np.pi))[0],
                                       rtol=1e-8, atol=1e-9)
        masks.append(support)
        table.append(dict(sample=ref["output"], label=dataset.class_to_idx[ref["class"]],
                          resolution=f"{w}x{h}", pixels=int(support.sum()), central_mass=round(f, 7),
                          phase_shuffled_mass=round(f0, 7), shuffled_iou=round(overlap, 7)))
        if (i+1) % 400 == 0:
            print(split, i+1, flush=True)
    data = dict(ids=[t["sample"] for t in table], support=torch.stack(masks))
    info = tag(spec, split)
    s.save(ROOT/f"{split}.pt", data, [s.json_hash(info)])
    metrics = {k: round(float(np.mean([r[k] for r in table])), 7) for k in
               ("central_mass", "phase_shuffled_mass", "shuffled_iou")}
    s.paths.write_once(s.DOC/f"support_{split}.json",
                       dict(**info, n=len(table), ids=s.json_hash(data["ids"]), metrics=metrics))
    s.write_rows(s.DOC/f"support_{split}.csv", table)
    print(split, len(table), metrics, flush=True)


if __name__ == "__main__":
    spec = s.setup("cpu")
    for group in ("val", "test"):
        run(spec, group)
