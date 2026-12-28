"""Audit a full native training run (or a chronological chain of resumed runs)."""
from __future__ import annotations

import json
import math

import torch

from ....common.artifacts import file_hash
from ....common.config import resolve_path
from ....common.models.diffusion import build_diffusion
from ....common.training.state import validate_resume_config
from .resources import read_json, save_tensor, tensor_digest


def audit(path, cfg, data, step, best, run_id):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (state.get("format") != "advpur_diffusion_v1" or state["method"] != "diffpure"
            or state["profile"] != "benchmark" or state["training_task"] != "train_diffusion"
            or state["model_config"] != cfg["diffusion"]["model"] or state["run_id"] != run_id
            or state["step"] != step or state["best_validation_loss"] != best
            or state["data_fingerprint"] != data["train"].fingerprint
            or state["validation_fingerprint"] != data["val"].fingerprint
            or state.get("objective_fingerprint") or state.get("reference_fingerprint")
            or state["training_config"]["diffusion"]["checkpoint"] is not None
            or state["training_config"]["classifier"]["sha256"] != cfg["classifier"]["sha256"]):
        raise ValueError("Native run, training objective or data mismatch")
    validate_resume_config(state, cfg, ("training", "purification"))
    ema = state["ema_state_dict"]
    if not all(torch.isfinite(tensor).all() for tensor in ema.values()):
        raise ValueError("Native EMA contains non-finite tensors")
    return dict(sha256=file_hash(path), step=step, ema=tensor_digest(ema.values()), run=run_id)


def select_native(cfg, data, folders):
    if cfg["profile"] != "benchmark" or not folders:
        raise ValueError("Provide the completed native training run directory")
    folders = [resolve_path(p) for p in folders]
    target = cfg["training"]["max_steps"]
    interval = cfg["training"]["save_every"]
    rows, runs = {}, []
    last_digest = None
    for folder in folders:
        meta = read_json(folder/"metadata.json")
        resources = meta["artifacts"]
        resume = resources.get("resume", {})
        if (meta["task"] != "train_diffusion" or meta["method"] != "diffpure"
                or meta["profile"] != "benchmark" or meta["dataset"] != cfg["dataset"]["name"]
                or resources["data_train"] != data["train"].fingerprint
                or resources["data_val"] != data["val"].fingerprint
                or not resources["diffusion_initialization"]["untrained"]
                or resume.get("sha256") != last_digest or resume.get("step", 0) != max(rows, default=0)):
            raise ValueError("Unrelated native segment or non-random starting point")
        last = folder/"checkpoints/last.pt"
        last_state = torch.load(last, map_location="cpu", weights_only=True, mmap=True)
        end = last_state["step"]
        if end <= max(rows, default=0) or end % interval:
            raise ValueError("Invalid native continuation step")
        for line in (folder/"logs/metrics.jsonl").read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if "validation_loss" in item and item["step"] <= end:
                if item["step"] in rows or not math.isfinite(item["validation_loss"]):
                    raise ValueError("Duplicate or invalid native validation checkpoint")
                rows[item["step"]] = dict(**item, run=meta["run_id"])
        if max(rows, default=0) != end:
            raise ValueError("Missing validation for native checkpoint")
        last_info = audit(last, cfg, data, end, rows[end]["best_validation_loss"], meta["run_id"])
        last_digest = last_info["sha256"]
        runs.append(dict(id=meta["run_id"], started=meta["started_at"], finished=meta.get("finished_at"),
                         code=meta["source_sha256"], last=last_info))
    if (meta["status"] != "completed" or resources["training_result"]["steps"] != target
            or list(rows) != list(range(interval, target+1, interval))):
        raise ValueError("Native training is incomplete")
    best = math.inf
    for step, row in rows.items():
        if row["validation_loss"] < best:
            best_step, best = step, row["validation_loss"]
        if row["best_validation_loss"] != best:
            raise ValueError("Inconsistent native EMA selection")
    run_id = rows[best_step]["run"]
    selected = folders[[r["id"] for r in runs].index(run_id)]/"checkpoints/best.pt"
    result = audit(selected, cfg, data, best_step, best, run_id)
    return selected, dict(runs=runs, best=result, validation_loss=best, trace=list(rows.values()))


def smoke_source(cfg, data, root):
    """Small random fixture for API checks only. Never registered as a trained prior."""
    if cfg["profile"] != "smoke":
        raise ValueError("A fixture cannot initialize a formal experiment")
    torch.manual_seed(17)
    model, _ = build_diffusion(cfg["diffusion"]["model"])
    source = root/"smoke_native.pt"
    checkpoint = dict(format="advpur_diffusion_v1", profile="smoke", method="diffpure",
                      model_config=cfg["diffusion"]["model"], data_fingerprint=data["train"].fingerprint,
                      ema_state_dict=model.state_dict())
    save_tensor(source, checkpoint)
    return source
