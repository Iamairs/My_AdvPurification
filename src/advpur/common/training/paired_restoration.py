"""Shared offline optimization, validation and resume for paired SAR restorers."""
import math

import torch

from ..artifacts import file_hash
from ..config import resolve_path
from ..data import PairedDataset, dataset_fingerprint, make_dataset, make_loader
from ..models.paired_restoration import FORMAT, build_restorer
from .state import batches_from_step, cpu_state, rng_state, restore_rng, validate_resume_config


def _paired(data, path, profile, epsilon):
    paired = PairedDataset(data, path)
    recipe = paired.manifest.get("recipe", {})
    attack = recipe.get("attack", {})
    if (paired.manifest.get("role") != "adversarial" or
            attack.get("norm", "").lower() != "linf" or
            not math.isclose(float(attack.get("epsilon", -1)), epsilon)):
        raise ValueError("Expected an adversarial manifest matching the training L-infinity budget")
    if profile != "smoke" and paired.manifest.get("profile") != "benchmark":
        raise ValueError("Expected benchmark pairing data for formal training")
    for sid, record in paired.records.items():
        split = record.get("split")
        if split not in {"train", "val"} or not sid.startswith(f"{split}/") or not record.get("sha256"):
            raise ValueError(f"Only hashed train/val pairs may enter training: {sid}")
    return paired


def _loss(model, batch, device, epsilon, auxiliary):
    clean, observed, _, ids = batch
    clean, observed = clean.to(device), observed.to(device)
    if (observed - clean).abs().amax() > epsilon + 1e-6:
        raise ValueError(f"Paired batch exceeds the L-infinity budget: {ids}")
    return model.training_loss(clean, observed, auxiliary=auxiliary)


def train(config, run, device):
    method, cfg = config["method"], config["training"]
    path = cfg.get("adversarial_pairs")
    if not path:
        raise ValueError("Set training.adversarial_pairs to the train/val paired manifest directory")
    if config["diffusion"].get("checkpoint"):
        raise ValueError("Use training.resume for continuation of a paired-restoration run")
    epsilon = float(cfg["epsilon"])
    if not 0 < epsilon <= 1:
        raise ValueError("training.epsilon must be in (0, 1]")
    train_images, val_images = (make_dataset(config, split) for split in ("train", "val"))
    train_set, val_set = (_paired(images, path, config["profile"], epsilon)
                          for images in (train_images, val_images))
    identity = {
        "data_train": dataset_fingerprint(train_images),
        "data_val": dataset_fingerprint(val_images),
        "pairs_sha256": file_hash(train_set.root / "manifest.json"),
    }
    for key, value in identity.items():
        run.record(key, value)
    run.record("pairing", {"recipe": train_set.manifest.get("recipe"), "role": "adversarial"})

    model = build_restorer(config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    amp = bool(cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = {key: value.detach().clone() for key, value in model.state_dict().items()}
    start, best = 0, float("inf")
    if resume := cfg.get("resume"):
        resume = resolve_path(resume)
        previous = torch.load(resume, map_location="cpu", weights_only=True)
        validate_resume_config(previous, config, [method, "training", "purification"])
        if (previous.get("format") != FORMAT or previous.get("training_task") != run.task or
                any(previous.get(key) != value for key, value in identity.items())):
            raise ValueError("Resume checkpoint task, train/val data or pairs have changed")
        model.load_state_dict(previous["state_dict"])
        optimizer.load_state_dict(previous["optimizer"])
        scaler.load_state_dict(previous["scaler"])
        ema = {key: value.to(device) for key, value in previous["ema_state_dict"].items()}
        restore_rng(previous["rng"])
        start, best = previous["step"], previous["best_validation_loss"]
        run.record("resume", {"step": start, "sha256": file_hash(resume)})

    maximum = int(cfg["max_steps"])
    if maximum <= start or min(int(cfg[key]) for key in ("batch_size", "save_every", "log_every")) < 1:
        raise ValueError("Invalid training or checkpoint intervals")
    if method == "dilca" and config[method]["contrast_weight"] and min(len(train_set), int(cfg["batch_size"])) < 2:
        raise ValueError("DiLCA contrastive training needs at least two scenes per minibatch")
    loader = {"batch_size": int(cfg["batch_size"]), "workers": int(config.get("workers", 0)),
              "pin_memory": device.type == "cuda"}
    seed = int(config["seed"])
    batches = batches_from_step(train_set, loader, seed, start)
    decay = float(cfg["ema_decay"])
    if not 0 <= decay < 1:
        raise ValueError("training.ema_decay must be in [0, 1)")

    @torch.no_grad()
    def validate():
        model.eval()
        total, count = 0., 0
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed + 19073)
            for batch in make_loader(val_set, loader):
                loss, _ = _loss(model, batch, device, epsilon, auxiliary=False)
                total += float(loss) * len(batch[0])
                count += len(batch[0])
        return total / count

    for step in range(start + 1, maximum + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            loss, terms = _loss(model, next(batches), device, epsilon, auxiliary=True)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite paired restoration loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]), error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            for key, value in model.state_dict().items():
                ema[key].lerp_(value, 1 - decay)
        if step == start + 1 or step % int(cfg["log_every"]) == 0:
            run.log(step=step, loss=float(loss.detach()), grad_norm=float(grad),
                    **{key: float(value.detach()) for key, value in terms.items()})
        if step == maximum or step % int(cfg["save_every"]) == 0:
            raw = cpu_state(model)
            model.load_state_dict(ema)
            validation = validate()
            model.load_state_dict(raw)
            if not math.isfinite(validation):
                raise FloatingPointError("Non-finite validation loss")
            improved = validation < best
            best = min(best, validation)
            run.log(step=step, validation_loss=validation, best_validation_loss=best)
            payload = {
                "format": FORMAT, "method": method, "profile": config["profile"], "run_id": run.id,
                "training_task": run.task, "step": step, "model_config": config[method],
                "state_dict": raw, "ema_state_dict": {key: value.detach().cpu() for key, value in ema.items()},
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state(),
                "training_config": config, "best_validation_loss": best, **identity,
            }
            run.checkpoint("last", payload)
            if improved:
                run.checkpoint("best", payload)
    run.record("training_result", {"steps": maximum, "best_validation_loss": best})
