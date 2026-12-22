"""Frozen protocols for training and reloading E3/E4 controls."""
import copy
from pathlib import Path

import torch

from paths import OUT, file_hash, json_hash, read
from data import load
from advpur.research.diffpure.aspect_discrimination import objectives, features, geometry


SEEDS = (8101,8102,8103)
COMMON = ("ce","near","same","self","supcon","near_free","same_free")
MODES = {"image": COMMON, "clf": ("raw","clean",*COMMON)}
EPOCHS = 12
BATCH = 32


def run_id(kind, mode, seed):
    if kind not in MODES or mode not in MODES[kind] or seed not in SEEDS:
        raise ValueError((kind,mode,seed))
    return f"{kind}_{mode}_{seed}"


def architecture(kind, base, device):
    if kind == "image":
        return objectives.ImageAdapter().to(device)
    if kind == "clf":
        # Fine-tune the complete pre-trained classifier, keep BN running moments fixed.
        return copy.deepcopy(base).to(device).requires_grad_(True).eval()
    raise ValueError(kind)


def protocol(spec):
    return dict(source=json_hash(spec), train=read(OUT/"cache/train/complete.json")["protocol"],
                val=read(OUT/"cache/val/complete.json")["protocol"],
                angles=read(OUT/"catalog.json")["ids_hash"],
                seeds=list(SEEDS), epochs=EPOCHS,batch=BATCH,optimizer="AdamW",weight_decay=.0001,
                lr=dict(clf=.00003,image=.0015),minimum_fraction=.1,edit_weight=.05,
                margin=.20,feature_weights=[2,2,2],contrast_weight=.25,temperature=.1,
                code={p.name:file_hash(p) for p in (Path(__file__),Path(__file__).with_name("fit.py"),
                      Path(geometry.__file__),Path(features.__file__),Path(objectives.__file__))})


def trained(spec, base, kind, mode, seed, device):
    name = run_id(kind,mode,seed)
    path = OUT/"models"/(name+".pt")
    payload = load(path,[json_hash(protocol(spec)),name])
    net = architecture(kind,base,device)
    net.load_state_dict(payload["state"],strict=True)
    net.eval().requires_grad_(False)
    return (net,None) if kind=="clf" else (base,net)
