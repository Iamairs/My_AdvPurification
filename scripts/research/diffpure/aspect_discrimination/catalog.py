"""Audit the real angles, validate raw-to-display conversion and lock the held-out chips."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from paths import BASE, DOC, RAW, OUT, file_hash, json_hash, read, source, split, write_once, init
from data import write_rows, save
from advpur.research.diffpure.aspect_discrimination.geometry import neighbors


def header(binary):
    head = binary[:4096].split(b"[EndofPhoenixHeader]", 1)
    if len(head) != 2:
        raise ValueError("Missing Phoenix header")
    fields = {}
    for line in head[0].decode("ascii", errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            fields[k.strip()] = v.strip()
    return fields


def image(binary, meta, upper):
    h, w = int(meta["NumberOfRows"]), int(meta["NumberOfColumns"])
    start = int(meta["PhoenixHeaderLength"]) + int(meta["native_header_length"])
    if len(binary) != int(meta["PhoenixSigSize"]) or len(binary) != start + h*w*8:
        raise ValueError(f"Unexpected magnitude plane for {meta['Filename']}")
    a = np.frombuffer(binary, dtype=">f4", offset=start, count=h*w).astype(np.float32).reshape(h,w).T
    if np.any(a<0) or not np.isfinite(a).all():
        raise ValueError("Invalid SAR magnitude")
    value = np.rint(np.sqrt(np.clip(a / upper, 0, 1)) * 255).astype(np.uint8)
    return np.array(Image.fromarray(value).resize((128,128), Image.Resampling.LANCZOS))


def record(meta, sid, name, label, split_name):
    angle = float(meta["TargetAz"]) % 360
    if not np.isfinite(angle):
        raise ValueError("Missing direction")
    return dict(sample=sid, split=split_name, label=label, name=name, serial=meta["TargetSerNum"].lower(),
                scene=meta["ParentScene"].lower(), depression=float(meta["DesiredDepression"]), az=angle)


def run(raw):
    init("cpu", .1)
    spec = source()
    seen, serials = set(), set()
    records = []
    summary = dict(source=json_hash(spec),raw_matches={}, splits=spec["splits"],
                   classes=spec["classifier"]["classes"], code=file_hash(Path(__file__)))
    for name in ("train","val","test"):
        ds = split(spec,name)
        manifest = read(ds.manifest_path)
        low, upper = manifest["display_clip_amplitude"]
        if low != 0 or manifest["gray_representation"] != "sqrt_amplitude":
            raise ValueError("Wrong gray mapping")
        for ref in ds.records:
            binary = (raw/ref["source"]).read_bytes()
            digest = hashlib.sha256(binary).hexdigest()
            if ref["source_sha256"] != digest or digest in seen:
                raise ValueError(f"Source changed or duplicate: {ref['source']}")
            seen.add(digest)
            h = header(binary)
            r = record(h, ref["output"], ref["class"], ds.class_to_idx[ref["class"]],name)
            serials.add((r["name"],r["serial"]))
            if (r["serial"] != ref["target_serial"].lower() or r["scene"] != ref["parent_scene"].lower()
                    or r["depression"] != float(ref["depression_degrees"])):
                raise ValueError("Metadata differs from conversion manifest")
            with Image.open(ds.root/ref["output"]) as img:
                if not np.array_equal(image(binary,h,upper),np.array(img)):
                    raise ValueError("Decoder did not reproduce input: "+ref["output"])
            records.append(r)
        summary["raw_matches"][name] = len(ds)
        print("Verified", name, len(ds), flush=True)
    groups = neighbors([r for r in records if r["split"]=="train"])
    summary["counts"] = {k:dict(min=min(map(len,v)),coverage=sum(bool(len(a)) for a in v),
                                     mean=float(np.mean(list(map(len,v))))) for k,v in groups.items()}
    print(summary["counts"])
    old = read(BASE/"transfer/protocol.json")
    excluded = set(spec["ids"]["test"][:200]) | set(old["ids"])
    rng = np.random.default_rng(122307)
    by_class = [rng.permutation([r["output"] for r in ds.records if r["class"]==cls and r["output"] not in excluded])
                for cls in ds.classes]
    # Draw before using any test outcomes. Angle metadata is not part of the inference inputs.
    held = [str(g[k]) for k in range(10) for g in by_class]
    if len(set(held))!=100 or excluded.intersection(held):
        raise ValueError("Incorrect EOT cohort")
    summary.update(held=held, seed=122307, ids_hash=json_hash(records), excluded=len(excluded))
    write_rows(DOC/"soc_angles.csv",records)
    write_once(OUT/"catalog.json", summary)
    variant = raw.parents[1] / "eoc-2-vv"/"raw"/"test"
    extra, values = [], []
    for path in sorted(p for p in variant.glob("*/*") if p.is_file()):
        binary = path.read_bytes()
        h = header(binary)
        cls, serial = path.parent.name.split("-",1)
        r = record(h, path.relative_to(variant).as_posix(), cls, ds.class_to_idx[cls], "vv")
        digest = hashlib.sha256(binary).hexdigest()
        if serial.lower()!=r["serial"] or (cls,r["serial"]) in serials or digest in seen:
            raise ValueError(f"Variant overlaps or mislabeled: {path}")
        seen.add(digest)
        r["sha256"] = digest
        extra.append(r)
        values.append(torch.from_numpy(image(binary,h,upper)).unsqueeze(0))
    if not extra:
        raise ValueError("No EOC-2 VV variants")
    print("VV",Counter((r["serial"],r["depression"]) for r in extra))
    write_rows(DOC/"vv_angles.csv",extra)
    save(OUT/"vv_raw.pt",dict(ids=[r["sample"] for r in extra],x=torch.stack(values),
                            y=torch.tensor([r["label"] for r in extra])),json_hash(extra))
    write_once(OUT/"vv_catalog.json", dict(n=len(extra),ids_hash=json_hash(extra),source=json_hash(summary)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=RAW)
    from paths import resolve_path
    run(resolve_path(p.parse_args().raw))
