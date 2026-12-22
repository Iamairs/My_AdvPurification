"""Rebuild the original clean-transport training data and paired DDIM evaluation."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from advpur.common.artifacts import atomic_json, file_hash, json_hash
from advpur.common.config import load_config, resolve_path
from advpur.common.data import make_dataset
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.classifier import load_classifier
from advpur.common.models.diffusion import DiffusionPurifier, load_diffusion
from advpur.research.diffpure.bias_bands import radial_dct

PROTOCOL = ROOT / "docs/research/diffpure/trajectory_information/protocol.json"
CHECKPOINT = ("outputs/diffpure/mstar_soc/resnet18/train_diffusion/2026-12-04/"
              "benchmark__s20261114__093924_9a145446/checkpoints/best.pt")
DEFAULT = "outputs/diffpure/diagnostics/clean_transport_full_20261222"
LEVELS = [39, 79, 119, 159, 179]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def response(model, process, x, noise):
    maps = []
    for level in LEVELS:
        t = torch.full((len(x),), level, device=x.device, dtype=torch.long)
        a = torch.as_tensor(process.alphas_cumprod[level], device=x.device)
        pair = []
        for field in (noise, -noise):
            state = process.q_sample(2 * x - 1, t, noise=field)
            eps = model(state, t)[:, :1]
            x0 = .5 + .5 * (state - (1 - a).sqrt() * eps) / a.sqrt()
            pair.append(radial_dct(F.avg_pool2d((x - x0) * 255, 4), high=1/8))
        maps.append((pair[0] + pair[1]) / 2)
    return torch.cat(maps, 1)


def observe(pur, x, noise, probe):
    t = torch.full((len(x),), 179, device=x.device, dtype=torch.long)
    state = pur.process.q_sample(2 * x - 1, t, noise=noise)
    z = ((1 + pur._reverse(state)) / 2).clamp(0, 1)
    q = response(pur.model, pur.process, x, probe)
    if not torch.isfinite(q).all() or not torch.isfinite(z).all():
        raise ValueError("Non-finite response or DDIM output")
    return dict(x=x.cpu(), z=z.cpu(), q=q.cpu())


def setup(args):
    source = read(PROTOCOL)
    cfg = load_config("configs/experiments/diffpure/mstar_asc_sde_eval.yaml", [
        f"paths.base_classifier={args.classifier}", f"diffusion.checkpoint={CHECKPOINT}",
        f"device={args.device}", "diffusion.use_ema=true", "evaluation.batch_size=10"])
    cfg["purification"] = source["sampling"]
    cfg["reproduction"] = {"status": "clean_transport_fixed_cache_validation"}
    data = {s: make_dataset(cfg, s) for s in ("train", "val", "test")}
    for s, ds in data.items():
        if ds.content_sha256 != source[s]["content"]:
            raise ValueError(f"Split changed: {s}")
    test = data["test"]
    _, ci = load_classifier(cfg["paths"]["base_classifier"], "cpu", expected_classes=test.classes)
    cache = MstarStandardAttackInputs(cfg["evaluation"]["standard_mstar_attack_run"],
                                      test, cfg["attacks"], ci)
    if ci["sha256"] != source["classifier"] or cache.provenance["cases"] != source["cache"]["cases"]:
        raise ValueError("Expected archived ResNet-18 and PGD-20/AA inputs")
    model, process, info = load_diffusion(cfg, args.device)
    if info["sha256"] != source["checkpoint"]:
        raise ValueError("Expected original native EMA")
    pur = DiffusionPurifier(model, process, cfg["diffusion"]["model"], source["sampling"]).eval()
    ids = list(source["test"]["ids"])
    taken = set(ids)
    ids.extend(r["output"] for r in test.records if r["output"] not in taken)
    if len(ids) != len(set(ids)) or len(ids) != 2425 or len(taken) != 200:
        raise ValueError("Unexpected evaluation partition")
    spec = dict(source=file_hash(PROTOCOL), config=cfg, classifier=ci, cache=cache.provenance,
                model=info, levels=LEVELS, batch=10, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(args.device), script=file_hash(Path(__file__)),
                splits={k: source[k]["content"] for k in data},
                ids=dict(train=source["train"]["ids"], val=source["val"]["ids"], test=ids))
    return source, data, cache, pur, spec


@torch.no_grad()
def run(args):
    torch.set_num_threads(3)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(0.075, device)
    out = resolve_path(args.output)
    out.mkdir(exist_ok=True, parents=True)
    source, data, cache, pur, spec = setup(args)
    plans = [("train", "train", 320, 771, 20261221), ("val", "val", 100, 773, 20261221),
             ("test", "test", 2425, 772, 20261221), ("repeat", "test", 200, 1772, 20262221)]
    spec["plans"] = plans
    meta = out / "protocol.json"
    if meta.exists() and json_hash(read(meta)) != json_hash(spec):
        raise ValueError("Incompatible protocol. Use a new run directory.")
    atomic_json(meta, spec)
    start = time.monotonic()
    print(out, json_hash(spec), flush=True)
    for stage, split, count, seed, probe_seed in plans:
        folder = out / stage
        folder.mkdir(exist_ok=True)
        ds = data[split]
        indices = {r["output"]: i for i, r in enumerate(ds.records)}
        ids = spec["ids"][split][:count]
        noise_rng = torch.Generator(device=device).manual_seed(seed)
        probe_rng = torch.Generator(device=device).manual_seed(probe_seed)
        for j in range(0, count, 10):
            keys = ids[j:j+10]
            shape = (len(keys), 1, 128, 128)
            noise = torch.randn(shape, device=device, generator=noise_rng)
            probe = torch.randn(shape, device=device, generator=probe_rng)
            path = folder / f"{j:04d}.pt"
            digest = path.with_suffix(".json")
            if digest.exists() and path.exists() and read(digest) == dict(ids=keys, sha256=file_hash(path)):
                continue
            images, labels, loaded = zip(*(ds[indices[s]] for s in keys))
            if list(loaded) != keys:
                raise ValueError("Source identity mismatch")
            x, y = torch.stack(images).to(device), torch.tensor(labels)
            views = {"clean": x}
            if split == "test":
                for case in spec["config"]["attacks"]:
                    views[case["algorithm"]] = cache.batch(case["name"], x, y, keys)
            outputs = {k: observe(pur, v, noise, probe) for k, v in views.items()}
            save(path, dict(ids=keys, labels=y, views=outputs))
            atomic_json(digest, dict(ids=keys, sha256=file_hash(path)))
            progress = dict(stage=stage, done=j+len(keys), count=count,
                            seconds=round(time.monotonic()-start, 2),
                            peak_mib=round(torch.cuda.max_memory_reserved(device)/2**20, 1))
            atomic_json(out / "progress.json", progress)
            if j % 100 == 0 or j+len(keys) == count:
                print(progress, flush=True)
    atomic_json(out / "collected.json", dict(protocol=json_hash(spec), seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--output", default=DEFAULT)
    run(parser.parse_args())
