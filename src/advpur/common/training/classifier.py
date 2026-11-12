from __future__ import annotations

import torch
from torch.nn import functional as F

from ..artifacts import file_hash
from ..config import resolve_path
from ..data import make_loader, PairedDataset
from ..models.classifier import base_classifier_path, load_classifier, create_classifier, fresh_classifier_like, classifier_payload
from ..attacks.pgd import pgd_eot
from .diffusion import training_datasets
from .state import rng_state, restore_rng, validate_resume_config


def train_classifier(config, run, device, role):
    valid_roles = {"shared": {"base"}, "rrpd": {"clean", "adversarial", "purified"}, "sar_adp": {"augmented"}}
    if role not in valid_roles.get(config["method"], set()):
        raise ValueError(f"Invalid classifier training role {role} for {config['method']}")
    augmented = role == "augmented"
    train, val = training_datasets(config, run, references=augmented, reference_purpose="classifier")
    offline = config.get("rrpd", {}).get("training_recipe") == "released_staged" and role in {"adversarial", "purified"}
    if offline:
        path = config["rrpd"].get("expert_data", {}).get(role)
        if not path:
            raise FileNotFoundError(f"rrpd.expert_data.{role} is required; run build_expert_data first")
        train, val = PairedDataset(train, path), PairedDataset(val, path)
        if config["profile"] != "smoke" and train.manifest.get("profile") == "smoke":
            raise ValueError("Smoke expert dataset cannot train formal experts")
        run.record("offline_expert_data", {"path": str(resolve_path(path)), "manifest_sha256": file_hash(resolve_path(path)/"manifest.json")})
    classes = train.original.classes if augmented or offline else train.classes
    settings = config["classifier_training"]
    if role == 'base' and not settings.get('initialize_from_existing', False):
        model = create_classifier(config['classifier'], classes).to(device)
        original = {'initialization': 'random', 'model_spec': model.model_spec}
    else:
        model, original = load_classifier(base_classifier_path(config), device, classes, trainable=True,
                                          expected_data=run.meta["artifacts"]["data_train"], settings=config.get('base_classifier', config['classifier']))
    run.record("base_classifier", original)
    if role != 'base' and not settings.get("initialize_from_existing", False):
        model = fresh_classifier_like(model, classes).to(device)
    attack_model = None
    purifier = None
    if role in {"adversarial", "purified"} and not offline:
        attack_model, _ = load_classifier(base_classifier_path(config), device, classes,
                                          expected_data=run.meta["artifacts"]["data_train"], settings=config.get('base_classifier', config['classifier']))
    if role == "purified" and not offline:
        from ...methods.factory import make_purifier
        purifier, record = make_purifier(config, device)
        purifier.requires_grad_(False).eval()
        run.record("purifier", record)
    optimizer_class = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}[settings.get("optimizer", "adamw")]
    optimizer = optimizer_class(model.parameters(), lr=float(settings["lr"]), weight_decay=float(settings.get("weight_decay", 0)))
    epochs = int(settings["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if settings.get("scheduler", "cosine") == "cosine" else torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
    start, best, best_epoch = 0, -1.0, 0
    if settings.get("resume"):
        path = resolve_path(settings["resume"])
        saved = torch.load(path, map_location="cpu", weights_only=True)
        resume_sections = ["classifier_training"]
        if config["method"] == "rrpd":
            resume_sections.append("rrpd")
            if role == "purified":
                resume_sections.append("purification")
        elif config["method"] == "sar_adp" and augmented:
            resume_sections.append("sar_adp")
        validate_resume_config(saved, config, resume_sections)
        if saved.get("training_role") != f"{config['method']}_{role}" or saved.get("data_fingerprint") != run.meta["artifacts"]["data_train"]:
            raise ValueError("Classifier resume role/data mismatch")
        if saved.get("validation_fingerprint") != run.meta["artifacts"]["data_val"] or saved.get("reference_fingerprint") != run.meta["artifacts"].get("references"):
            raise ValueError("Classifier resume validation/reference data changed")
        if saved.get("offline_expert_fingerprint") != run.meta["artifacts"].get("offline_expert_data"):
            raise ValueError("Offline expert training dataset changed")
        model.backbone.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start, best = int(saved["epoch"]), float(saved["best_validation_accuracy"])
        best_epoch = int(saved.get("best_epoch", start))
        restore_rng(saved["rng"])
        run.record("resume", {"path": str(path), "sha256": file_hash(path), "epoch": start})
    if epochs <= start:
        raise ValueError("epochs must exceed resumed epoch")
    loader_cfg = {"batch_size": int(settings["batch_size"]), "workers": int(config.get("workers", 0)), "pin_memory": device.type == "cuda"}

    def inputs(batch):
        if offline:
            _, reference, y, _ = batch
            return reference.to(device), y.to(device)
        if augmented:
            x, reference, y, _ = batch
            return torch.cat([x, reference]).to(device), torch.cat([y, y]).to(device)
        x, y, _ = batch
        x, y = x.to(device), y.to(device)
        if role == "adversarial":
            # Training-side target choice is explicit; joint/adaptive training is separately available.
            target = model if settings.get("attack_target", "base") == "current" else attack_model
            was_training = model.training
            model.eval()
            xa = pgd_eot(target, x, y, config["rrpd"]["training_attack"])
            model.train(was_training)
            return torch.cat([x, xa]), torch.cat([y, y])
        if role == "purified":
            source = pgd_eot(attack_model, x, y, config["rrpd"]["training_attack"]) if settings.get("purify_training_adversaries", True) else x
            with torch.no_grad():
                purified = purifier(source)
            return torch.cat([x, purified]), torch.cat([y, y])
        return x, y

    for epoch in range(start + 1, epochs + 1):
        model.train()
        loss_sum, correct, count = 0.0, 0, 0
        generator = torch.Generator().manual_seed(int(config["seed"]) + epoch)
        for batch in make_loader(train, loader_cfg, shuffle=True, generator=generator):
            x, y = inputs(batch)
            augmentation = settings.get('augmentation', {})
            padding = int(augmentation.get('random_crop_padding', 0))
            if padding:
                height, width = x.shape[-2:]
                padded = F.pad(x, (padding,)*4, mode='reflect')
                offsets = torch.randint(0, 2*padding+1, (len(x), 2)).tolist()
                x = torch.stack([image[:, top:top+height, left:left+width] for image, (top, left) in zip(padded, offsets)])
            if augmentation.get('horizontal_flip', False):
                mask = torch.rand(len(x), device=x.device) < .5
                x = torch.where(mask[:, None, None, None], x.flip(-1), x)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if role in {"adversarial", "purified"} and not offline:
                loss = loss * 2  # Eq.8/9 sum of two mean CE terms, rather than their average.
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings.get("grad_clip", 5)))
            optimizer.step()
            loss_sum += float(loss.detach()) * len(y)
            correct += int(logits.detach().argmax(1).eq(y).sum())
            count += len(y)
        model.eval()
        val_correct, val_total = 0, 0
        for batch in make_loader(val, loader_cfg):
            x, y = inputs(batch)
            with torch.no_grad():
                val_correct += int(model(x).argmax(1).eq(y).sum())
            val_total += len(y)
        accuracy = val_correct / val_total
        improved = accuracy > best
        if improved:
            best_epoch = epoch
        best = max(best, accuracy)
        scheduler.step()
        run.log(epoch=epoch, train_loss=loss_sum/count, train_accuracy=correct/count,
                validation_accuracy=accuracy, best_validation_accuracy=best)
        saved = classifier_payload(model, classes, config, epoch=epoch, run_id=run.id,
                                   training_role=f"{config['method']}_{role}", best_validation_accuracy=best, best_epoch=best_epoch,
                                   optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng_state(),
                                   data_fingerprint=run.meta["artifacts"]["data_train"],
                                   validation_fingerprint=run.meta["artifacts"]["data_val"],
                                   reference_fingerprint=run.meta["artifacts"].get("references"), training_config=config)
        saved["offline_expert_fingerprint"] = run.meta["artifacts"].get("offline_expert_data")
        if improved:
            run.checkpoint("best", saved)
        run.checkpoint("last", saved)
        patience = settings.get("early_stop_patience")
        if patience is not None and epoch-best_epoch >= int(patience):
            run.log(early_stopped=True, epoch=epoch, best_epoch=best_epoch, patience=int(patience))
            break
    run.record("training_result", {"epochs": epoch, "requested_epochs": epochs, "best_epoch": best_epoch,
                                  "best_validation_accuracy": best, "role": role})
