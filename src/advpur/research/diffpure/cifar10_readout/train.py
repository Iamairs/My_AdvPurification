"""The clean shared training budget, implemented for a three-channel epsilon target."""
from __future__ import annotations

import copy
import time

import torch

from ....common.artifacts import atomic_json, file_hash
from ....common.models import diffusion
from ..mstar_linear import training
from ..mstar_linear.resources import save_tensor, tensor_digest
from . import protocol as p


def identity(cfg, train):
    settings = cfg["cifar_readout"]
    if train.fingerprint["split"] != "train" or len(train) != settings["train_count"]:
        raise ValueError("Only selected clean training images may fit the prior")
    return dict(training=train.stamp(), model=settings["rgb_model"], settings=settings["prior"],
                objective="epsilon_mse_rgb", amp="bfloat16", optimizer="fused_adamw", grad_clip=1.,
                version=str(torch.__version__), code=p.code(__file__, p.__file__, training.__file__, diffusion.__file__))


def loss_rgb(output, target):
    if (target.ndim != 4 or target.size(1) != 3 or output.shape != (len(target), 6, *target.shape[-2:])):
        raise ValueError("Expected three epsilon channels and three unused variance channels")
    return torch.nn.functional.mse_loss(output[:, :3].float(), target)


def load(cfg, train, device):
    folder = p.output(cfg) / "prior"
    meta = p.read(folder / "training.json")
    final = folder / "ema.pt"
    spec = identity(cfg, train)
    if (meta["identity"] != spec or meta["step"] != spec["settings"]["steps"]
            or meta["sha256"] != file_hash(final)):
        raise ValueError("Unverified or incomplete RGB shared prior")
    state = torch.load(final, weights_only=True, map_location="cpu")
    if state["identity"] != spec or tensor_digest(state["ema"].values()) != meta["ema"]:
        raise ValueError("Mismatched EMA")
    model, process = diffusion.build_diffusion(spec["model"], device)
    model.load_state_dict(state["ema"], strict=True)
    return model.eval().requires_grad_(False), process, meta


def run(cfg, train, device):
    start_time = time.monotonic()
    folder = p.output(cfg) / "prior"
    final, progress = folder / "ema.pt", folder / "progress.pt"
    if final.exists() and (folder / "training.json").exists():
        load(cfg, train, device)
        print("Verified completed RGB prior")
        return
    spec = identity(cfg, train)
    settings = spec["settings"]
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The matched recipe requires BF16")
    torch.manual_seed(settings["seed"])
    model, process = diffusion.build_diffusion(spec["model"], device)
    model.train()
    if sum(w.numel() for w in model.parameters()) != 23780678 or process.num_timesteps != 1000:
        raise ValueError("Unexpected U-Net capacity or time schedule")
    draws = training.Draws("shared", settings, train, process, device)
    shadow = copy.deepcopy(model).eval().requires_grad_(False)
    params, average = list(model.parameters()), list(shadow.parameters())
    opt = torch.optim.AdamW(params, lr=settings["lr"], weight_decay=0., fused=True)
    stamp = dict(initial=tensor_digest(params), **draws.stamp)
    first, logs, previous_time = 0, [], 0.
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if (state["identity"] != spec or any(state["stamp"][k] != v for k, v in stamp.items())
                or tensor_digest(state["ema"].values()) != state["digest"]):
            raise ValueError("Refusing to resume another training job")
        first, stamp, logs = state["step"], state["stamp"], state["logs"]
        if first != logs[-1]["step"] or first % settings["save_every"]:
            raise ValueError("Incomplete snapshot")
        model.load_state_dict(state["model"], strict=True)
        shadow.load_state_dict(state["ema"], strict=True)
        opt.load_state_dict(state["optimizer"])
        draws.restore(state["rng"])
        previous_time = logs[-1]["seconds"]
        del state
    print("Matched clean RGB training", first, "to", settings["steps"], train.stamp(),
          torch.cuda.get_device_name(device), flush=True)
    rolling = torch.zeros(3, device=device)
    for step in range(first+1, settings["steps"]+1):
        x, t, eps = draws.inputs(step)
        if step == 1:
            stamp["first_inputs"] = tensor_digest([x, t, eps])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_rgb(model(x, t), eps)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(average, params, 1-settings["ema"])
            rolling.add_(torch.stack((loss, norm, t.float().mean())))
        if step % settings["log_every"] == 0:
            stats = rolling/settings["log_every"]
            if not stats.isfinite().all() or stats.min() <= 0:
                raise FloatingPointError("Invalid RGB training state")
            row = dict(step=step, loss=stats[0].item(), gradient=stats[1].item(), mean_t=stats[2].item(),
                       seconds=round(previous_time+time.monotonic()-start_time, 2),
                       peak_mib=torch.cuda.max_memory_allocated(device)//2**20)
            logs.append(row)
            atomic_json(folder/"trace.json", logs)
            rolling.zero_()
            if step == settings["log_every"] or step % 1000 == 0:
                print(row, flush=True)
        if step % settings["save_every"] == 0 and step < settings["steps"]:
            save_tensor(progress, dict(identity=spec, step=step, stamp=stamp, model=model.state_dict(),
                                        ema=shadow.state_dict(), digest=tensor_digest(shadow.state_dict().values()),
                                        optimizer=opt.state_dict(), rng=draws.state(), logs=logs))
    if (logs[-1]["step"] != settings["steps"] or tensor_digest(average) == stamp["initial"]
            or not all(v.isfinite().all() for v in shadow.state_dict().values())):
        raise ValueError("Missing or invalid trained weights")
    weights = shadow.state_dict()
    digest = save_tensor(final, dict(identity=spec, ema=weights))
    report = dict(identity=spec, step=logs[-1]["step"], stamp=stamp, logs=logs,
                  sha256=digest, ema=tensor_digest(weights.values()), parameters=sum(w.numel() for w in params))
    atomic_json(folder/"training.json", report)
    load(cfg, train, device)
    if progress.is_file():
        progress.unlink()  # Only the verified intermediate state of this training run.
    print("Verified final EMA", report["sha256"], logs[-1], flush=True)
