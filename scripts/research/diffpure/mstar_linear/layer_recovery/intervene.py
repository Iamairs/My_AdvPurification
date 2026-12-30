"""Check spatial and mean shifts with the existing frozen tail, no optimization."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, json_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear.cross_attack import engine, protocol
from advpur.research.diffpure.mstar_linear.layer_recovery import capture as c, intervene as iv
from advpur.research.diffpure.mstar_linear.spatial import audit


@torch.no_grad()
def run(cfg, device, policy):
    start = time.monotonic()
    data = c.inputs(cfg)
    z, fields = c.fields(data, device)
    streams = c.groups(data, z)
    dest = resolve_path(cfg["linear_retraining"]["output"])/"layer_recovery_v1"
    meta = c.read_json(dest/"completed.json")["identity"]
    if (meta["test_ids"] != data["test_ids"] or meta["fields"] != fields or meta["policy"] != policy
            or meta["code"] != {k: c.file_hash(ROOT/k) for k in meta["code"]}):
        raise ValueError("Observation protocol changed")
    model, net = c.inference.load_trained("shared", device)
    pur = model.purifier
    obs = c.response.Observation(pur, data["gain"], data["train"], device)
    render = obs.render((*c.SINGLE[:3], "ddim01"))
    images = {tag: {} for tag in ("raw", *iv.SINGLE)}
    for key in ("train", "x", "a", "x2", "a2"):
        batch, field = streams[key]
        if key in ("train", "x", "a"):
            images["raw"][key] = batch
        chunks = {tag: [] for tag in iv.SINGLE}
        for x, noise in zip(batch.split(c.BATCH), field.split(c.BATCH), strict=True):
            x, noise = x.to(device), noise.to(device)
            estimates, _ = render(None, x, noise)
            estimates["q140"] = c.diagnostics.clean_estimate(pur, x, noise, 140).clamp(0, 1)
            for tag, value in estimates.items():
                chunks[tag].append(value.cpu())
        for tag, chunks_for_tag in chunks.items():
            images[tag][key] = torch.cat(chunks_for_tag)
    rows, records = [], {}
    truth = data["truth"]
    draws = audit.indices(len(truth))
    raw_centers = None
    for tag, items in images.items():
        base = protocol.cached(dest/(tag+".pt"), meta)["pred" if tag == "raw" else "original"]
        domain = iv.centers(c.extract(net, items["train"], device))
        if tag == "raw":
            raw_centers = domain
        for role, image in items.items():
            if role == "train":
                continue
            features = c.extract(net, image, device)
            if not torch.equal(features[0], base[role]):
                raise ValueError("Replayed predictions differ")
            measured = iv.classify(net, features, raw_centers, domain, device)
            for layer, pred in measured.items():
                records[f"{tag}/{role}/{layer}"] = {k: "".join(map(str, p.tolist())) for k, p in pred.items()}
                for k, p in pred.items():
                    ref = {"fixed_shuffle": "fixed_mean", "fixed_relu_shuffle": "fixed_relu"}.get(k, "unchanged")
                    diff = (p == truth).double()-(pred[ref] == truth).double()
                    rows.append(dict(stage=tag, role=role, layer=layer, intervention=k, n=len(truth),
                                     correct=int((p == truth).sum()), changed=int((p != pred[ref]).sum()),
                                     versus=ref, **audit.interval(diff.numpy()*100, draws)))
        print(tag, round(time.monotonic()-start, 1), "s", flush=True)
    out = c.ROOT/"results"
    c.protocol.save_csv(out/"tail.csv", rows)
    atomic_json(out/"tail.json", dict(post_hoc=True, observation=json_hash(meta), table=c.file_hash(out/"tail.csv"),
                code=engine.code(__file__, iv.__file__), permutations_seed=iv.SHUFFLE_SEED, predictions=records,
                seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print("checked", len(rows), "interventions", flush=True)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose only one idle GPU")
    torch.set_num_threads(3)
    config = c.resources.configuration()
    seed_everything(config["seed"])
    with evaluation_arithmetic("strict_fp32") as arithmetic, sdpa_kernel(SDPBackend.MATH):
        run(config, torch.device("cuda:0"), dict(**arithmetic, attention="math"))
