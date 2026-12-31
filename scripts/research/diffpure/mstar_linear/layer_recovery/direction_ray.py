"""Offline diagnostic of sufficient step size vs direction, using existing image views."""
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import resources, inference
from advpur.research.diffpure.mstar_linear.cross_attack import engine, protocol as p
from advpur.research.diffpure.mstar_linear.layer_recovery import capture as c

from advpur.research.diffpure.mstar_linear.layer_recovery.direction_ray import feasible
from direction_score import load_images, TEMP

STAGES = ("raw","noise","blur","strong","zero10","zero30","pair30","ddim01","ddim10","ddim20")


@torch.no_grad()
def run(bundle, device, policy):
    start = time.monotonic()
    x, labels = bundle["test"].clean, bundle["test"].labels
    meta = resources.read_json(TEMP/"done.json")["identity"]
    assert meta["policy"]==policy and meta["protocol"]==file_hash(p.TABLES/"protocol.json")
    train = bundle["train"].fingerprint
    cfg = bundle["cfg"]["classifier"]
    base, info = resources.load_classifier(cfg["checkpoint"], device, train["classes"], expected_data=train, settings=cfg)
    assert info["sha256"]==resources.READER
    nets = engine.readers(bundle, base, device)
    def logits(key, images):
        return torch.cat([engine.descriptor(nets[key],key,b.to(device))[1].cpu() for b in images.split(p.BATCH)])
    clean = {key:logits(key,x).argmax(1)==labels for key in nets}
    rows = []
    for group in bundle["identity"]["groups"]:
        key, attack = group.split("/")
        imgs = load_images(group,meta)
        a = logits(key,imgs["raw"])
        eligible = clean[key] & (a.argmax(1)!=labels)
        for stage in STAGES[1:]:
            b = logits(key,imgs[stage])
            success = b.argmax(1)==labels
            fail = eligible & ~success
            possible, less, more = feasible(a,b,labels)
            assert not (fail & less & more).any()
            rows.append(dict(source=key,attack=attack,stage=stage,n=len(a),eligible=int(eligible.sum()),
                             recovered=int((eligible&success).sum()),failed=int(fail.sum()),
                             shorter=int((fail&less).sum()),longer=int((fail&more).sum()),
                             never=int((fail&~possible).sum())))
    p.SAVE(c.ROOT/"direction/rays.csv",rows)
    print(round(time.monotonic()-start,2),"s",torch.cuda.max_memory_allocated()//2**20,"MiB")


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one available GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(p.load(cfg), torch.device("cuda:0"), dict(**policy, attention="math"))
