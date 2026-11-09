from __future__ import annotations

import torch
from torch.nn import functional as F

from ...common.config import resolve_path
from ...common.models.classifier import base_classifier_path, load_classifier, classifier_payload
from ...common.training.diffusion import training_datasets
from ...common.training.state import cpu_state, rng_state, restore_rng, batches_from_step, validate_resume_config
from ...common.data import make_loader
from ...common.attacks.pgd import pgd_eot, mean_logits
from ..factory import make_purifier
from .experts import ExpertEnsemble
from .system import RRPD


def train_joint(config, run, device):
    """Paper Eq.7-12 objective with train-only adversaries and held-out validation.

    Joint optimization and the native SAR prior are explicit reconstruction choices;
    the released code does not provide an executable joint-training entry point.
    """
    train, val = training_datasets(config, run)
    if not config["diffusion"].get("checkpoint"):
        raise FileNotFoundError("Joint RRPD training requires a pretrained diffusion prior")
    purifier, info = make_purifier(config, device, trainable=True)
    run.record("diffusion_initialization", info)
    cfg = config["rrpd"]["joint"]
    teacher, teacher_info = load_classifier(base_classifier_path(config), device, train.classes, expected_data=run.meta["artifacts"]["data_train"], settings=config.get('base_classifier', config['classifier']))
    run.record("attack_teacher", teacher_info)
    roles = ["clean", "adversarial", "purified"]
    experts = []
    for role in roles:
        path = base_classifier_path(config) if cfg.get("initialize_experts_from_base", True) else config["rrpd"]["experts"][role]
        expert_settings = dict(config.get('base_classifier', config['classifier']))
        if path != base_classifier_path(config): expert_settings.pop('sha256', None)
        expert, record = load_classifier(path, device, train.classes, trainable=True, expected_data=run.meta["artifacts"]["data_train"], settings=expert_settings)
        experts.append(expert)
        run.record("expert_initialization_" + role, record)
    optimizer = torch.optim.AdamW([{"params": purifier.model.parameters(), "lr": float(cfg["lr_diffusion"])},
                                   {"params": [p for e in experts for p in e.parameters()], "lr": float(cfg["lr_experts"])}], weight_decay=0)
    start, best = 0, -1.0
    if cfg.get("resume"):
        saved = torch.load(resolve_path(cfg["resume"]), map_location="cpu", weights_only=True)
        validate_resume_config(saved, config, ["rrpd", "purification", "diffusion"])
        if saved["data_fingerprint"] != run.meta["artifacts"]["data_train"] or saved["model_config"] != config["diffusion"]["model"]:
            raise ValueError("RRPD joint resume data/model mismatch")
        if saved.get("validation_fingerprint") != run.meta["artifacts"]["data_val"]:
            raise ValueError("RRPD joint validation data changed")
        purifier.model.load_state_dict(saved["diffusion_state_dict"])
        for expert, state in zip(experts, saved["expert_state_dicts"]):
            expert.load_state_dict(state)
        optimizer.load_state_dict(saved["optimizer"])
        start, best = int(saved["step"]), float(saved["best_validation_accuracy"])
        restore_rng(saved["rng"])
    if int(cfg["max_steps"]) <= start:
        raise ValueError("RRPD joint max_steps must exceed resumed step")
    loader_cfg = {"batch_size": int(cfg["batch_size"]), "workers": 0}
    batches = batches_from_step(train, loader_cfg, config["seed"], start)
    for step in range(start + 1, int(cfg["max_steps"]) + 1):
        x, y, _ = next(batches)
        x, y = x.to(device), y.to(device)
        xa = pgd_eot(teacher, x, y, config["rrpd"]["training_attack"])
        purifier.train()
        for expert in experts:
            expert.train()
        optimizer.zero_grad(set_to_none=True)
        xp = purifier(xa)
        lp = F.mse_loss(xp, x)
        lc = F.cross_entropy(experts[0](x), y)
        la = F.cross_entropy(experts[1](x), y) + F.cross_entropy(experts[1](xa), y)
        lr = F.cross_entropy(experts[2](x), y) + F.cross_entropy(experts[2](xp), y)
        loss = lp + float(cfg["beta"]) * (lc + la + lr)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite joint RRPD loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], float(cfg.get("grad_clip", 5)))
        optimizer.step()
        run.log(step=step, loss=float(loss.detach()), reconstruction_loss=float(lp.detach()), clean_loss=float(lc.detach()), adversarial_loss=float(la.detach()), purified_loss=float(lr.detach()))
        if step % int(cfg["save_every"]) == 0 or step == int(cfg["max_steps"]):
            system = RRPD(purifier, ExpertEnsemble(experts, config["rrpd"]["random_weights"], config["rrpd"]["fusion"], config["rrpd"]["scale"])).eval()
            correct, count = 0, 0
            for vx, vy, _ in make_loader(val, loader_cfg):
                vx, vy = vx.to(device), vy.to(device)
                va = pgd_eot(teacher, vx, vy, config["rrpd"]["training_attack"])
                correct += int(mean_logits(system, va, int(cfg.get("validation_repeats", 1))).argmax(1).eq(vy).sum())
                count += len(vy)
            accuracy = correct/count
            improved = accuracy > best
            best = max(best, accuracy)
            run.log(step=step, validation_accuracy=accuracy, validation_protocol="base_classifier_adversaries", best_validation_accuracy=best)
            saved = {"format": "advpur_rrpd_joint_v1", "profile": config["profile"], "step": step,
                     "model_config": config["diffusion"]["model"], "diffusion_state_dict": cpu_state(purifier.model),
                     "expert_state_dicts": [cpu_state(e) for e in experts], "optimizer": optimizer.state_dict(),
                     "rng": rng_state(), "best_validation_accuracy": best, "data_fingerprint": run.meta["artifacts"]["data_train"],
                     "validation_fingerprint": run.meta["artifacts"]["data_val"], "training_config": config}
            run.checkpoint("last_joint", saved)
            for tag in (["last", "best"] if improved else ["last"]):
                state = cpu_state(purifier.model)
                run.checkpoint(tag + "_diffusion", {"format": "advpur_diffusion_v1", "method": "rrpd", "profile": config["profile"],
                               "run_id": run.id, "model_config": config["diffusion"]["model"], "state_dict": state, "ema_state_dict": state,
                               "data_fingerprint": run.meta["artifacts"]["data_train"]})
                for role, expert in zip(roles, experts):
                    run.checkpoint(tag + "_" + role, classifier_payload(expert, train.classes, config, run_id=run.id, training_role="rrpd_"+role, step=step))
    run.record("training_result", {"steps": int(cfg["max_steps"]), "best_validation_accuracy": best})
