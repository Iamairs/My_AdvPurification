"""Recheck raw CW and DeepFool decisions on the existing 200 indices. Never generate attacks."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.common.evaluation.mstar_linear_cache import LinearArchive
from advpur.common.models.classifier import load_classifier
from advpur.research.diffpure.mstar_linear import inference, resources, sampled


def assigned_batches(positions, count, batch=32):
    """Keep the original slot and batch shape with zero padding, never fetch a different test sample."""
    full = count//batch*batch
    pending = {}
    for i, pos in enumerate(positions):
        if not 0 <= pos < count:
            raise ValueError("Invalid archive position")
        size = batch if pos < full else count-full
        slot = pos % batch
        choices = pending.setdefault(size, [])
        for assignment in choices:
            if slot not in assignment:
                assignment[slot] = i
                break
        else:
            choices.append({slot: i})
    return [(size, pairs) for size, groups in pending.items() for pairs in groups]


@torch.no_grad()
def replay(model, images, policy, device, *, size=10, disable_tf32=False, batches=None):
    model.to(device)
    with evaluation_arithmetic(policy):
        if disable_tf32:
            torch.backends.cudnn.allow_tf32 = False
        if batches is None:
            return torch.cat([model(x.to(device)).cpu() for x in images.split(size)])
        scores = images.new_full((len(images), 10), torch.nan)
        for n, pairs in batches:
            block = images.new_zeros((n, *images.shape[1:]))
            block[list(pairs)] = images[list(pairs.values())]
            scores[list(pairs.values())] = model(block.to(device)).cpu()[list(pairs)]
        if not scores.isfinite().all():
            raise ValueError("Incomplete slot replay")
        return scores


def main():
    cfg = resources.configuration()
    chips, sources, archived = sampled.inputs(cfg)
    archive = LinearArchive(cfg["paths"]["mstar_linear_adv"], make_dataset(cfg, "test", full=True))
    positions = {archive.ids[i]: j for j, i in enumerate(archive.evaluation)}
    batches = assigned_batches([positions[sid] for sid in chips.ids], len(positions))
    root = resolve_path(cfg["linear_retraining"]["output"])/sampled.FOLDER
    scored = resources.read_json(root/"input/sample_metrics.json")
    if chips.ids != scored["ids"] or chips.labels.tolist() != scored["labels"]:
        raise ValueError("Changed sample order")
    model, info = load_classifier(cfg["classifier"]["checkpoint"], "cpu", chips.fingerprint["classes"],
                                  expected_data=chips.fingerprint, settings=cfg["classifier"])
    out = dict(scope="numerical replay only", n=len(chips), ids=chips.fingerprint["sample_ids_sha256"],
               source=info["sha256"], torch=str(torch.__version__), device=torch.cuda.get_device_name(0),
               batch=10, code=file_hash(__file__), groups={},
               replay_notes="Fixed sample order, partial last batch. Slot replay pads unused positions with zeros.")
    for key in ("cw", "deepfool"):
        local = torch.tensor(scored["results"]["input"][key]["resnet18"])
        records = out["groups"][key] = dict(archive_correct=int((archived[key] == chips.labels).sum()))
        cpu = replay(model, sources[key], "default", "cpu")
        strict = replay(model, sources[key], "strict_fp32", "cuda")
        if not torch.equal(strict.argmax(1), local):
            raise ValueError("Strict replay and scored decisions differ")
        margin = strict.topk(2).values
        gap = (margin[:, 0]-margin[:, 1])[local != archived[key]]
        records["strict_vs_archive_gap_range"] = [float(gap.min()), float(gap.max())] if len(gap) else None
        for name, scores in (
            ("cpu", cpu), ("cuda_strict_fp32", strict),
            ("cuda_default", replay(model, sources[key], "default", "cuda")),
            ("cuda_default_cudnn_tf32_off", replay(model, sources[key], "default", "cuda", disable_tf32=True)),
            ("cuda_default_batch16", replay(model, sources[key], "default", "cuda", size=16)),
            ("cuda_default_batch32", replay(model, sources[key], "default", "cuda", size=32)),
            ("cuda_strict_fp32_batch32", replay(model, sources[key], "strict_fp32", "cuda", size=32)),
            ("cuda_default_original_slot32", replay(model, sources[key], "default", "cuda", batches=batches)),
        ):
            pred = scores.argmax(1)
            records[name] = dict(correct=int((pred == chips.labels).sum()), agreed_archive=int((pred == archived[key]).sum()),
                                 agreed_score=int((pred == local).sum()), max_abs_diff_vs_cpu=float((scores-cpu).abs().max()))
            print(key, name, records[name])
    atomic_json(inference.RECORDS/"precision200.json", out)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one GPU via CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(3)
    main()
