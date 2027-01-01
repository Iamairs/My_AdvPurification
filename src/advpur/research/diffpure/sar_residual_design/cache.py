"""Precompute the two frozen candidates on train/validation only, in FP32."""

import time

import torch

from ....common.artifacts import file_hash, json_hash
from ..paired_displacement import drift, mechanism
from ..paired_displacement import model as paired
from . import model, protocol as p


def path_and_stamp(root, chips, split, kind, seed, batch):
    if split not in ("train", "val") or kind not in ("clean", "observed"):
        raise ValueError("Candidate caching is only for training and validation")
    stamp = p.identity(chips, seed, batch)
    stamp.update(split=split, kind=kind, code={k: file_hash(mod.__file__) for k, mod in
                 dict(model=model, paired=paired, drift=drift, mechanism=mechanism).items()})
    return root / "candidates" / f"{split}_{kind}_{seed}.pt", stamp


def checked(path, stamp, n):
    payload = p.cp.cached(path, stamp)
    pair = model.Candidates(**payload)
    for field, shape in zip(pair, ((n, 1, 128, 128), (n, 1, 128, 128), (n, 6, 31, 31)), strict=True):
        if field.shape != shape or field.dtype != torch.float32 or not field.isfinite().all():
            raise ValueError("Unexpected candidate tensor")
    return pair


def groups(data, plan):
    for split, chips in data.items():
        seeds = plan["fields"][split]
        for seed in seeds if isinstance(seeds, list) else [seeds]:
            for kind in ("observed", "clean"):
                yield split, chips, kind, seed


def check_screen(data, plan):
    part = data["val"]
    ids = p.spatial.sample(part.labels, plan["subset_seed"])
    rec = p.read(p.DOC / "screen/protocol.json")
    if (rec["identity"] != p.identity(p.spatial.subset(part, ids), plan["fields"]["val"], plan["batch_generate"])
            or not rec["check"]["endpoint_exact"]):
        raise ValueError("Repeat the validation screen for this configuration")


@torch.no_grad()
def run(cfg, plan, root, device):
    data = p.development(cfg)
    check_screen(data, plan)
    pur = p.diffusion(cfg, device)
    batch = plan["batch_generate"]
    for split, chips, kind, seed in groups(data, plan):
        path, stamp = path_and_stamp(root, chips, split, kind, seed, batch)
        if path.with_suffix(".json").exists():
            checked(path, stamp, len(chips))
            print("verified", path.name, flush=True)
            continue
        start = time.monotonic()
        z = p.noise(chips, seed)
        images = getattr(chips, kind)
        outputs = []
        for j, (a, b) in enumerate(zip(images.split(batch), z.split(batch), strict=True)):
            pair = model.generate(pur, a.to(device), b.to(device))
            outputs.append([v.cpu() for v in pair])
            if (j + 1) % 20 == 0:
                print(path.stem, (j + 1) * batch, len(chips), round(time.monotonic() - start, 2), flush=True)
        pair = model.Candidates(*(torch.cat(v) for v in zip(*outputs)))
        p.cp.stamped_save(path, pair._asdict(), stamp)
        print(path.name, json_hash(stamp), round(time.monotonic() - start, 2), "s", flush=True)
