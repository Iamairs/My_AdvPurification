"""Read the additional 30 degree and CV chips, with source-level de-duplication."""
from __future__ import annotations
import hashlib
from pathlib import Path
from collections import Counter

import numpy as np
import torch

from paths import (DOC, OUT, RAW, atomic_json, file_hash, init, json_hash, read, source, split, write_once)
from data import load, save, valid, write_rows
from catalog import header,image,record
from report import csv_rows

PATH = OUT/"external"
FOLDERS = ("eoc-1-t72-a64","eoc-1-t72-132","eoc-2-cv")


def get_extra(spec,stage):
    cfg = read(PATH/"protocol.json")
    meta = read(PATH/"complete.json")
    if cfg["source"]!=json_hash(spec) or meta["protocol"]!=json_hash(cfg):
        raise ValueError("External source changed")
    rows = [r for r in csv_rows(DOC/"external_chips.csv") if r["split"]==stage]
    if meta[stage]!=json_hash(rows):
        raise ValueError("External metadata changed")
    pack = load(PATH/(stage+".pt"),[meta["protocol"],meta[stage]])
    if (pack["ids"]!=[r["sample"] for r in rows] or pack["y"].tolist()!=[int(r["label"]) for r in rows]):
        raise ValueError("Incorrect external identities")
    return dict(raw=pack["x"].float()/255,y=pack["y"],ids=pack["ids"]),rows


def run():
    init("cpu",.1)
    spec = source()
    cfg = dict(source=json_hash(spec),folders=list(FOLDERS),code=file_hash(Path(__file__)),
               decoder=file_hash(Path(__file__).with_name("catalog.py")))
    key = json_hash(cfg)
    seen,raw_ids,decoded = {},set(),set()
    for name in ("train","val","test"):
        ds = split(spec,name)
        for i,row in enumerate(ds.records):
            raw_ids.add(row["source_sha256"])
            decoded.add(hashlib.sha256((ds[i][0]*255).round().byte().numpy().tobytes()).hexdigest())
    vv = csv_rows(DOC/"vv_angles.csv")
    raw_ids.update(r["sha256"] for r in vv)
    packed = load(OUT/"vv_raw.pt",read(OUT/"vv_catalog.json")["ids_hash"])
    decoded.update(hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in packed["x"])
    upper = read(ds.manifest_path)["display_clip_amplitude"][1]
    rows,duplicates = [],[]
    groups = {"dep30":[],"cv":[]}
    for part in FOLDERS:
        root = RAW.parents[1]/part/"raw/test"
        if not root.is_dir():
            raise ValueError(root)
        stage = "dep30" if part.startswith("eoc-1") else "cv"
        for path in sorted(f for f in root.glob("*/*") if f.is_file()):
            binary = path.read_bytes()
            info = header(binary)
            raw_hash = hashlib.sha256(binary).hexdigest()
            sid = part+"/"+path.relative_to(root).as_posix()
            cls = path.parent.name.split("-")[0]
            data = record(info,sid,cls,ds.class_to_idx[cls],stage)
            if stage=="cv" and data["serial"]!=path.parent.name.split("-")[1].lower():
                raise ValueError("Vehicle mismatch")
            if stage=="dep30" and data["depression"]!=30:
                raise ValueError("Wrong depression")
            if len(binary)!=int(info["PhoenixSigSize"]):
                complete = RAW.parents[1]/FOLDERS[0]/"raw/test"/path.relative_to(root)
                recovered = complete.read_bytes()
                if (part!=FOLDERS[1] or not recovered.startswith(binary) or header(recovered)!=info
                        or hashlib.sha256(recovered).hexdigest() not in seen):
                    raise ValueError("No verified replacement for truncated duplicate")
                duplicates.append(dict(discarded=sid,retained=FOLDERS[0]+"/"+path.relative_to(root).as_posix(),
                                       same_raw=False,sha256=raw_hash,truncated=True))
                continue
            x = image(binary,info,upper)
            pixel_hash = hashlib.sha256(x.tobytes()).hexdigest()
            if raw_hash in raw_ids or pixel_hash in decoded:
                raise ValueError("Overlaps previous chips")
            if raw_hash in seen or pixel_hash in seen:
                earlier = seen.get(raw_hash,seen.get(pixel_hash))
                if earlier["name"]!=cls or earlier["serial"]!=data["serial"]:
                    raise ValueError("Duplicate with differing label")
                duplicates.append(dict(discarded=sid,retained=earlier["sample"],
                                       same_raw=earlier["sha256"]==raw_hash,sha256=raw_hash,truncated=False))
                continue
            data.update(sha256=raw_hash,display_sha256=pixel_hash)
            seen[raw_hash]=seen[pixel_hash]=data
            rows.append(data)
            groups[stage].append(torch.from_numpy(x).unsqueeze(0))
    write_once(PATH/"protocol.json",cfg)
    write_rows(DOC/"external_chips.csv",rows)
    if duplicates:
        write_rows(DOC/"external_duplicates.csv",duplicates)
    info = dict(protocol=key,duplicates=len(duplicates))
    for stage in groups:
        meta = [r for r in csv_rows(DOC/"external_chips.csv") if r["split"]==stage]
        info[stage] = json_hash(meta)
        pack = dict(ids=[r["sample"] for r in meta],x=torch.stack(groups[stage]),
                    y=torch.tensor([int(r["label"]) for r in meta]))
        save(PATH/(stage+".pt"),pack,[key,info[stage]])
        print(stage,len(meta),Counter((r["name"],r["serial"],r["depression"]) for r in meta))
    atomic_json(PATH/"complete.json",info)
    atomic_json(DOC/"external_protocol.json",dict(config=cfg,checks=info))
    print("duplicates",len(duplicates))


if __name__=="__main__":
    run()
