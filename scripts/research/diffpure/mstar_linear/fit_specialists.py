"""Fit three separate frozen-classifier readouts on clean training chips only."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.research.diffpure.mstar_linear import inference, readout, resources, specialist
from advpur.research.diffpure.mstar_linear.resources import read_json, tensor_digest
from advpur.research.diffpure.reference_mechanism.ablation import estimate


@torch.no_grad()
def descriptors(shared, classifiers, train, field, settings, device):
    if train.fingerprint["split"] != "train" or len(train) != resources.COUNTS["train"]:
        raise ValueError("Clean training chips only")
    if any(p.requires_grad for m in (shared, *classifiers.values()) for p in m.parameters()):
        raise ValueError("All feature and diffusion networks must be frozen")
    pairs = {key: ([], []) for key in classifiers}
    checks = {}
    batch = settings["feature_batch"]
    for clean, noise in zip(train.clean.split(batch), field.split(batch), strict=True):
        x = clean.to(device)
        first = estimate(shared.purifier.process, shared.purifier.noise_model, x, noise.to(device),
                         settings["actual"], settings["condition"])
        for key, net in classifiers.items():
            obs = specialist.features(key, net, first)[0]
            target = specialist.features(key, net, x)[1]
            if key not in checks:
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    original = net(x)
                restored = specialist.logits(key, net, target)
                torch.testing.assert_close(restored, original, atol=1e-5, rtol=1e-5)
                checks[key] = dict(n=len(x), max_error=float((original-restored).abs().max()))
            pairs[key][0].append(obs.cpu())
            pairs[key][1].append(target.cpu())
    return {key: (torch.cat(obs), torch.cat(target), checks[key]) for key, (obs, target) in pairs.items()}


def fit(device):
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    plan = cfg["linear_retraining"]
    source = read_json(inference.RECORDS/"training.json")
    checkpoint = resolve_path(source["stages"]["shared"]["path"])
    shared, _ = inference.load_trained("shared", device)
    train = resources.read_chips(cfg)["train"]
    root = resolve_path(plan["output"])/"shared"/specialist.FOLDER
    settings = plan["readout"]
    field = readout.fields(train.clean, settings["noise_seed"], settings["noise_batch"], device)
    field_digest = tensor_digest([field])
    if field_digest != source["readouts"]["shared"]["field"]:
        raise ValueError("Expected the same training draw as the ResNet-18 readout")
    identities, classifiers = {}, {}
    for key in specialist.DIMS:
        identity = specialist.identity(cfg, key, train.fingerprint, checkpoint)
        identities[key] = identity
        if (root/key/"reader.json").is_file():
            readout.load_readout(root/key, identity, "cpu")
        else:
            classifiers[key] = specialist.classifier_for(key, train.fingerprint, device)[0]
    if classifiers:
        print("collecting clean descriptors", list(classifiers), len(train), flush=True)
        paired = descriptors(shared, classifiers, train, field, settings, device)
        del classifiers, shared
        torch.cuda.empty_cache()
        for key, (observations, targets, check) in paired.items():
            reader, trace = readout.regress(observations, targets, settings, descriptor_dims=specialist.DIMS[key])
            payload = dict(identity=identities[key], trace=trace, reader=reader.state_dict())
            digest = resources.save_tensor(root/key/"reader.pt", payload)
            atomic_json(root/key/"reader.json",
                        dict(identity=identities[key], trace=trace, sha256=digest, field=field_digest, head_check=check,
                             observations=tensor_digest([observations]), targets=tensor_digest([targets])))
            print("fitted", key, trace[-1], check, flush=True)
    report = {}
    for key, identity in identities.items():
        readout.load_readout(root/key, identity, "cpu")
        record = read_json(root/key/"reader.json")
        if (record["field"] != field_digest or record["head_check"]["n"] != settings["feature_batch"]
                or [r["epoch"] for r in record["trace"]] != list(range(1, settings["epochs"]+1))):
            raise ValueError("Unverified specialist")
        report[key] = dict(path=(root/key/"reader.pt").relative_to(ROOT).as_posix(), **record)
    if (len({item["sha256"] for item in report.values()}) != len(specialist.DIMS)
            or len({item["identity"]["classifier"] for item in report.values()}) != len(specialist.DIMS)):
        raise ValueError("Repeated classifier or readout")
    atomic_json(inference.RECORDS/"specialists.json", dict(readouts=report, fit_code=file_hash(__file__)))
    print("checked three independent MLPs", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one GPU via CUDA_VISIBLE_DEVICES")
    fit(torch.device("cuda:0"))
