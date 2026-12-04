from __future__ import annotations

import copy
import math

import torch
from torch.nn import functional as F

from ..artifacts import file_hash
from ..config import resolve_path
from ..data import make_dataset, PairedDataset, dataset_fingerprint, make_loader
from ..models.image_io import prepare_model_input
from ..models.diffusion import load_diffusion, DiffusionPurifier
from ..models.classifier import base_classifier_path, load_classifier
from ..attacks.pgd import pgd_eot
from .state import cpu_state, rng_state, restore_rng, batches_from_step, validate_resume_config


def prepare_images(x, model_cfg):
    return prepare_model_input(x, model_cfg)


def training_datasets(config, run, references=False, reference_purpose="diffusion"):
    train = make_dataset(config, "train")
    val = make_dataset(config, "val")
    run.record("data_train", dataset_fingerprint(train))
    run.record("data_val", dataset_fingerprint(val))
    if references:
        path = config["sar_adp"].get(reference_purpose + "_references") or config["sar_adp"].get("references")
        if not path:
            raise FileNotFoundError(f"sar_adp.{reference_purpose}_references required; generate that reference set first")
        train, val = PairedDataset(train, path), PairedDataset(val, path)
        if config["profile"] != "smoke" and train.manifest.get("profile") == "smoke":
            raise ValueError("Smoke references cannot train formal models")
        run.record("references", {"purpose": reference_purpose, "path": str(resolve_path(path)), "manifest_sha256": file_hash(resolve_path(path) / "manifest.json"), "recipe": train.manifest.get("recipe")})
    return train, val


def train_diffusion(config, run, device, finetune_dpm=False, objective=None):
    if config['diffusion'].get('backend') == 'score_sde':
        raise ValueError('score_sde currently loads published priors for evaluation; train with the upstream score-sde training entry, or explicitly select guided_diffusion for native training')
    if finetune_dpm and config["method"] != "rrpd":
        raise ValueError("DPM reconstruction fine-tuning is an RRPD task")
    train, val = training_datasets(config, run, references=config["method"] == "sar_adp")
    if objective is not None:
        train, val = objective.datasets(config, train, val, run)
    model, process, info = load_diffusion(config, device, trainable=True)
    run.record("diffusion_initialization", info)
    cfg = config["training"]
    parameters = list(model.parameters())
    if objective is not None:
        parameters.extend(objective.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0)))
    amp = bool(cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = {key: value.detach().clone() for key, value in model.state_dict().items()}
    start, best = 0, float("inf")
    resume = cfg.get("resume")
    if resume:
        payload = torch.load(resolve_path(resume), map_location="cpu", weights_only=True)
        sections = ["training", "purification"] + (["rrpd"] if finetune_dpm else [])
        if objective is not None:
            sections.append(objective.config_section)
        validate_resume_config(payload, config, sections)
        if payload.get("training_task") != run.task or payload.get("data_fingerprint") != run.meta["artifacts"]["data_train"]:
            raise ValueError("Resume training task or data changed")
        if payload["model_config"] != config["diffusion"]["model"]:
            raise ValueError("Resume model config changed")
        if payload.get("validation_fingerprint") != run.meta["artifacts"]["data_val"] or payload.get("reference_fingerprint") != run.meta["artifacts"].get("references"):
            raise ValueError("Resume validation data or reference images changed")
        if payload.get("objective_fingerprint") != run.meta["artifacts"].get("training_objective"):
            raise ValueError("Resume training objective or paired data changed")
        model.load_state_dict(payload["state_dict"])
        if objective is not None:
            objective.load_state_dict(payload["objective_state_dict"])
        optimizer.load_state_dict(payload["optimizer"])
        scaler.load_state_dict(payload["scaler"])
        ema = {k: v.to(device) for k, v in payload["ema_state_dict"].items()}
        start, best = int(payload["step"]), float(payload["best_validation_loss"])
        restore_rng(payload["rng"])
        run.record("resume", {"path": str(resolve_path(resume)), "sha256": file_hash(resolve_path(resume)), "step": start})
    if int(cfg["max_steps"]) <= start:
        raise ValueError("max_steps must exceed the resumed step")
    loader_cfg = {"batch_size": int(cfg["batch_size"]), "workers": int(config.get("workers", 0)), "pin_memory": device.type == "cuda"}
    batches = batches_from_step(train, loader_cfg, int(config["seed"]), start)
    purifier = DiffusionPurifier(model, process, config["diffusion"]["model"], config["purification"]) if finetune_dpm else None
    attacker = None
    if finetune_dpm:
        attacker, record = load_classifier(config["classifier"]["checkpoint"], device, val.classes if hasattr(val, "classes") else val.original.classes,
                                  expected_data=run.meta["artifacts"]["data_train"], settings=config.get('base_classifier', config['classifier']))
        run.record("attack_classifier", record)

    def payload(step):
        state = {"format": "advpur_diffusion_v1", "method": config["method"], "profile": config["profile"],
                "training_task": run.task, "run_id": run.id, "model_config": config["diffusion"]["model"],
                "state_dict": cpu_state(model), "ema_state_dict": {k: v.detach().cpu() for k, v in ema.items()},
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "step": step,
                "best_validation_loss": best, "rng": rng_state(), "training_config": config,
                "data_fingerprint": run.meta["artifacts"]["data_train"],
                "validation_fingerprint": run.meta["artifacts"]["data_val"],
                "reference_fingerprint": run.meta["artifacts"].get("references")}
        if objective is not None:
            state["objective_state_dict"] = cpu_state(objective)
            state["objective_fingerprint"] = run.meta["artifacts"]["training_objective"]
        return state

    @torch.no_grad()
    def validate():
        model.eval()
        total, count = 0.0, 0
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(int(config["seed"]) + 19073)
            for batch in make_loader(val, loader_cfg):
                if objective is not None:
                    loss, _ = objective(model, process, batch, device, include_aux=False)
                else:
                    target = batch[1] if config["method"] == "sar_adp" else batch[0]
                    target = prepare_images(target.to(device), config["diffusion"]["model"])
                    times = torch.randint(process.num_timesteps, (len(target),), device=device)
                    loss = process.training_losses(model, target, times)["loss"]
                total += float(loss.sum())
                count += loss.numel()
        model.train()
        return total / count

    step = start
    try:
        model.train()
        for step in range(start + 1, int(cfg["max_steps"]) + 1):
            batch = next(batches)
            optimizer.zero_grad(set_to_none=True)
            components = {}
            if finetune_dpm:
                x = batch[0].to(device)
                xadv = pgd_eot(attacker, x, batch[1].to(device), config["rrpd"]["training_attack"])
                loss = F.mse_loss(purifier(xadv), x)
            else:
                with torch.autocast(device_type=device.type, enabled=amp):
                    if objective is not None:
                        batch_loss, components = objective(model, process, batch, device)
                        loss = batch_loss.mean()
                    else:
                        target = batch[1] if config["method"] == "sar_adp" else batch[0]
                        x = prepare_images(target.to(device), config["diffusion"]["model"])
                        times = torch.randint(process.num_timesteps, (len(x),), device=device)
                        loss = process.training_losses(model, x, times)["loss"].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite diffusion training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, float(cfg.get("grad_clip", 1.0)))
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    if value.is_floating_point():
                        ema[name].lerp_(value.detach(), 1 - float(cfg.get("ema_decay", .9999)))
                    else:
                        ema[name].copy_(value)
            if step % int(cfg.get("log_every", 10)) == 0 or step == start + 1:
                run.log(step=step, loss=float(loss.detach()), grad_norm=float(grad_norm),
                        **{name: float(value.detach().mean()) for name, value in components.items()})
            if step % int(cfg["save_every"]) == 0 or step == int(cfg["max_steps"]):
                # DPM's validation must use the reconstruction objective, not DSM loss.
                original_state = cpu_state(model)
                model.load_state_dict(ema)
                if finetune_dpm:
                    model.eval()
                    val_losses = []
                    for vx, vy, _ in make_loader(val, loader_cfg):
                        vx, vy = vx.to(device), vy.to(device)
                        va = pgd_eot(attacker, vx, vy, config["rrpd"]["training_attack"])
                        with torch.no_grad():
                            val_losses.append((float(F.mse_loss(purifier(va), vx)) * len(vx), len(vx)))
                    validation = sum(a for a, _ in val_losses) / sum(b for _, b in val_losses)
                    model.train()
                else:
                    validation = validate()
                model.load_state_dict(original_state)
                if not math.isfinite(validation):
                    raise FloatingPointError("Non-finite validation loss")
                improved = validation < best
                best = min(best, validation)
                run.log(step=step, validation_loss=validation, best_validation_loss=best)
                if improved:
                    run.checkpoint("best", payload(step))
                run.checkpoint("last", payload(step))
    except KeyboardInterrupt:
        # A signal may arrive during optimizer/EMA/validation. Only an already
        # committed last.pt is a coherent resumable state; never label a partial
        # in-memory update as the preceding completed step.
        run.record("interruption", {"resume_from": str(run.path / "checkpoints/last.pt")
                                   if (run.path / "checkpoints/last.pt").exists() else resume})
        raise
    run.record("training_result", {"steps": step, "best_validation_loss": best})
