"""Single-device observation of frozen ResNet features. No model updates."""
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
from advpur.common.artifacts import atomic_json, seed_everything
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear.cross_attack import engine, protocol
from advpur.research.diffpure.mstar_linear.layer_recovery import capture as c, metrics as m
from advpur.research.diffpure.reference_mechanism.image_measures import measures


def examples(images, features):
    result = {"image": images[:3].clone()}
    for layer in range(1, 5):
        v = features[layer][:3]
        result[layer] = (v-v.mean((2, 3), keepdim=True)).square().mean(1).sqrt()
    return result


def analyze(tag, raw, maps, data, device):
    replay = c.replay(tag, maps, data)
    vectors, distribution, local = {}, {}, {}
    truth = data["truth"].to(device)
    for layer in range(1, 5):
        local[layer] = m.localized(raw, maps, data["x"], layer)
        for view in m.VIEWS:
            before = m.describe(raw, layer, view, device)
            after = m.describe(maps, layer, view, device)
            values, shifts = m.four_way(before, after, truth, data["labels"].to(device))
            if any(v.shape != truth.shape or not v.isfinite().all() for v in values.values()):
                raise ValueError("Bad per-chip value")
            vectors[layer, view] = {k: v.cpu() for k, v in values.items()}
            distribution[layer, view] = shifts
            del before, after
    return dict(values=vectors, distribution=distribution, regions=local, replay=replay,
                original={k: maps[k][0] for k in m.KEYS[:4]})


@torch.no_grad()
def run(cfg, device, policy):
    start = time.monotonic()
    data = c.inputs(cfg)
    z, fields = c.fields(data, device)
    if policy != data["meta"]["arithmetic"]:
        raise ValueError("Different numerical policy")
    streams = c.groups(data, z)
    dest = resolve_path(cfg["linear_retraining"]["output"])/"layer_recovery_v1"
    _, net = c.inference.load_trained("shared", device)
    raw = {key: c.extract(net, data[key], device) for key in ("train", "x", "a")}
    meta = dict(dataset=c.resources.VERSION, manifest=c.resources.MANIFEST, reader=c.resources.READER,
                scope="fixed_resnet18_pgd_linear_mstar", test_ids=data["test_ids"], classes=data["classes"],
                test_hash=data["meta"]["test_ids"], train_ids=data["meta"]["train_ids"],
                archive=data["meta"]["archive"]["resnet18"], training_gain=data["gain"],
                weights={k: data["report"]["stages"][k]["sha256"] for k in c.MODELS},
                train_n=len(data["train"]), batch=c.BATCH, fields=fields, policy=policy,
                device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                shapes=list(map(list, c.SHAPES)), stages=list(c.STAGES),
                grid={k: (torch.linspace(0, level-1, 20).round().long().flip(0)+1).tolist()
                      for k, (_, level) in c.MODELS.items()}, steps=list(c.STEPS),
                code=engine.code(__file__, c.__file__, m.__file__, c.response.__file__,
                                 c.diagnostics.__file__, c.sampled.__file__, c.readout.__file__,
                                 c.inference.__file__, c.fg.__file__, c.resources.__file__),
                original_replay=c.replay("raw", raw, data))
    baseline = {key: raw[key][0] for key in ("x", "a")}
    demos = {k: examples(data[k], raw[k]) for k in ("x", "a")}
    original = dict(pred=baseline, image=measures(data["a"], data["x"]), examples=demos)
    protocol.stamped_save(dest/"raw.pt", original, meta)
    print("verified input", meta["test_hash"], "baseline", meta["original_replay"], flush=True)
    for name in c.MODELS:
        for tag, net, images in c.collect(name, data, streams, device):
            maps = {k: c.extract(net, image, device) for k, image in images.items()}
            record = analyze(tag, raw, maps, data, device)
            record["examples"] = examples(images["a"], maps["a"])
            record["image"] = measures(images["a"], data["x"])
            record["stage"] = tag
            protocol.stamped_save(dest/(tag+".pt"), record, meta)
            row = record["values"][1, "map"]
            print(tag, "Layer1 X/A, DX/DA, X/DA, recentered, independent",
                  [round(float(row[k].mean()), 4) for k in ("x_a", "dx_da", "x_da", "x_da_centered", "dx_da2")],
                  "old", record["replay"], "time", round(time.monotonic()-start, 1), flush=True)
            del maps, record, images
    peak = torch.cuda.max_memory_allocated()/2**20
    atomic_json(dest/"completed.json", dict(identity=meta, seconds=time.monotonic()-start, peak_mib=peak))
    print("complete", round(time.monotonic()-start, 1), "seconds", round(peak), "MiB", flush=True)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose only one idle GPU")
    torch.set_num_threads(3)
    config = c.resources.configuration()
    seed_everything(config["seed"])
    with evaluation_arithmetic("strict_fp32") as arithmetic, sdpa_kernel(SDPBackend.MATH):
        run(config, torch.device("cuda:0"), dict(**arithmetic, attention="math"))
