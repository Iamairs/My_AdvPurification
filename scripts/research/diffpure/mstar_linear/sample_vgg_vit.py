"""Compare frozen VGG-19 and ViT on the same images and their own cached PGD inputs."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, json_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.common.models.classifier import load_classifier
from advpur.research.diffpure.mstar_linear import cross_read as cr, inference, readout, resources, sampled, specialist
from advpur.research.diffpure.mstar_linear.resources import read_json, tensor_digest


def run_one(root, protocol, previous, chips, sources, archived, field, name, device, readers):
    model = None if name == "input" else inference.load_trained(name, device)[0]
    guides = {}
    if name in inference.SPECIALISTS:
        for key in inference.EXTRA_READERS:
            guide, _ = inference.load_specialist(key, device, shared=model, name=name)
            guides[key] = guide
    files = {}
    for source, x in sources.items():
        started = time.monotonic()
        path = root/name/(source+".json")
        binding = dict(protocol=json_hash(protocol), name=name, source=source)
        if path.exists():
            record = read_json(path)
            if record["binding"] != binding or record["sha256"] != json_hash(record["results"]):
                raise ValueError(f"Stale or inconsistent result at {path}")
            results = record["results"]
        else:
            results = cr.score(model, guides, readers, chips, x, field, protocol["settings"], device)
            atomic_json(path, dict(binding=binding, results=results, sha256=json_hash(results)))
        if source in cr.ANCHORS:
            cr.replay(previous, chips, name, source, results, protocol["field"])
        if name == "input" and source != "clean":
            equal = int((archived[source] == torch.tensor(results["input"][source])).sum())
            print(source, "archived agreement", equal, "/", len(chips), flush=True)
        files[source] = file_hash(path)
        correct = {stage: [int((torch.tensor(row[k]) == chips.labels).sum()) for k in inference.EXTRA_READERS]
                   for stage, row in results.items()}
        print(name, source, correct, round(time.monotonic()-started, 2), "s", flush=True)
    return files


def run(cfg, device, arithmetic):
    previous = read_json(inference.RECORDS/"sample200.json")
    chips, sources, archived = cr.inputs(cfg, previous)
    settings = sampled.settings(cfg)
    if previous["arithmetic"] != arithmetic or previous["torch"] != str(torch.__version__):
        raise ValueError("Numerical setup differs from the original sample")
    root = resolve_path(cfg["linear_retraining"]["output"])/cr.FOLDER
    field = readout.fields(chips.clean, settings["seed"], 48, device)
    primary, info = load_classifier(cfg["classifier"]["checkpoint"], device, chips.fingerprint["classes"],
                                    expected_data=chips.fingerprint, settings=cfg["classifier"])
    readers = {cr.RESNET: primary}
    hashes = {cr.RESNET: info["sha256"]}
    for key in specialist.DIMS:
        readers[key], info = specialist.classifier_for(key, chips.fingerprint, device)
        hashes[key] = info["sha256"]
    if any(hashes[k] != chips.fingerprint["attacks"][k]["source_classifier"] for k in cr.GUIDES):
        raise ValueError("Classifier/PGD source mismatch")
    records = [inference.RECORDS/"training.json", inference.RECORDS/"sample200.json",
               *[inference.specialist_record(name) for name in inference.SPECIALISTS]]
    protocol = dict(settings={k: v for k, v in settings.items() if k != "independent_classifier"},
                    dataset=chips.fingerprint, field=tensor_digest([field]), classifiers=hashes, arithmetic=arithmetic,
                    torch=str(torch.__version__), device=torch.cuda.get_device_name(device),
                    records={p.name: file_hash(p) for p in records},
                    code={Path(p).name: file_hash(p) for p in (__file__, cr.__file__, sampled.__file__, inference.__file__)})
    files = {}
    for name in cr.MODELS:
        gc.collect()
        torch.cuda.empty_cache()
        files[name] = run_one(root, protocol, previous, chips, sources, archived, field, name, device, readers)
    atomic_json(root/"complete.json", dict(protocol=protocol, files=files, ids=chips.ids, labels=chips.labels.tolist()))
    print("finished", len(chips), "peak allocated MiB", round(torch.cuda.max_memory_allocated()/2**20), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one GPU via CUDA_VISIBLE_DEVICES")
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"))
