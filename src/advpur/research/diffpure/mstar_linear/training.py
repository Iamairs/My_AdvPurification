"""Single-slot retraining of the shared, B0/D1 and direct75 diffusion networks."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import time

import torch

from ....common.artifacts import atomic_json, file_hash, json_hash
from ....common.models import diffusion
from ....methods.diffpure import asc_supervision
from ...sar_structure import clean_training
from ...sar_structure import bridge
from ..trajectory_bridge import path
from . import resources
from .resources import read_json, save_tensor, tensor_digest


def stages(cfg):
    plan = cfg["linear_retraining"]
    return {"shared": plan["shared"], "b0": plan["paired_sde"], "d1": plan["paired_sde"],
            **{f"direct75_{level}": dict(plan["direct75"], level=level) for level in plan["direct75"]["levels"]}}


def order(n, steps, batch, seed):
    rng = torch.Generator().manual_seed(seed+50000)
    count = steps*batch
    ids = torch.cat([torch.randperm(n, generator=rng) for _ in range(math.ceil(count/n))])
    return ids[:count].view(steps, batch)


class Draws:
    """Only shared training needs advancing RNGs. Other recipes key each batch by its step."""

    def __init__(self, name, settings, data, process, device):
        self.name, self.settings, self.data = name, settings, data
        self.process, self.device = process, device
        seed, steps, batch = (settings[k] for k in ("seed", "steps", "batch"))
        self.streams = {}
        self.stamp = {}
        if name == "shared":
            self.clean = data.clean.to(device)*2-1
            self.ids = order(len(data), steps, batch, seed).to(device)
            self.streams = {key: torch.Generator(device=device).manual_seed(seed+offset)
                            for key, offset in (("gaussian", 100000), ("time", 200000))}
            self.stamp["order"] = tensor_digest([self.ids])
            self.a = torch.as_tensor(process.alphas_cumprod**.5, dtype=torch.float32, device=device)
            self.b = torch.as_tensor((1.-process.alphas_cumprod)**.5, dtype=torch.float32, device=device)
        elif name in ("b0", "d1"):
            if batch != 2 or settings["level"] != 120:
                raise ValueError("B0/D1 require the original two slots and 120 noise levels")
        elif name == f"direct75_{settings['level']}":
            self.clean, self.observed = data.clean.to(device), data.observed.to(device)
            self.board = path.Schedule(process, settings["level"])
            # A smoke run uses only the first two draws of a complete 40-step cycle.
            draws = path.grid_draws(len(data), max(40, steps), batch, seed)
            self.ids, self.times, self.rolled = draws
            self.ids = self.ids.to(device)
            self.stamp.update(order=tensor_digest(draws), grid=self.board.grid)
        else:
            raise ValueError("Unknown training recipe")

    def state(self):
        return {k: gen.get_state() for k, gen in self.streams.items()}

    def restore(self, state):
        if state.keys() != self.streams.keys():
            raise ValueError("Missing training RNG stream")
        for key, value in state.items():
            self.streams[key].set_state(value)

    def inputs(self, step):
        if self.name == "shared":
            x = self.clean[self.ids[step-1]]
            t = torch.randint(1000, (len(x),), generator=self.streams["time"], device=self.device)
            eps = torch.randn(x.shape, generator=self.streams["gaussian"], device=self.device)
            state = self.a[t, None, None, None]*x+self.b[t, None, None, None]*eps
            if step == 1:
                torch.testing.assert_close(state, self.process.q_sample(x, t, noise=eps), atol=0, rtol=0)
            return state, t, eps
        if self.name in ("b0", "d1"):
            return clean_training.draw_batch(self.data, step, self.settings["seed"], self.device)[:4]
        indices = self.ids[step-1]
        clean = self.clean[indices]
        rng = torch.Generator(device=self.device).manual_seed(self.settings["seed"]+10000+step)
        noise = torch.randn(clean.shape, generator=rng, device=self.device)
        return path.training_pair(None, self.board, "direct75", clean, self.observed[indices], noise,
                                  int(self.times[step-1]), bool(self.rolled[step-1]))

    def objective(self, model, items, bf16):
        if self.name in ("b0", "d1"):
            x, y, t, noise = items
            loss, parts = clean_training.matched_objective(model, self.process, x, y, t, noise, self.name)
            return loss, (parts["main"], parts["auxiliary"], t.float().mean())
        state, t, target = items
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            output = model(state, t)[:, :1].float()
            if self.name == "shared":
                loss = torch.nn.functional.mse_loss(output, target)
                return loss, (loss, loss.new_zeros(()), t.float().mean())
            error = (output-target).square().flatten(1).mean(1)
            cut = len(error)*3//4
            return error.mean(), (error[:cut].mean(), error[cut:].mean(), t.float().mean())


def identity(cfg, name, data, pair_info, source, device):
    params = stages(cfg)[name]
    if (name == "shared") != (source is None):
        raise ValueError("Only the shared U-Net starts from random weights in this queue")
    if source and cfg["profile"] != "smoke":
        state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        shared = name.startswith("direct75")
        task = "linear_retraining" if shared else "train_diffusion"
        if (state.get("training_task") != task or state["profile"] != "benchmark"
                or state["data_fingerprint"] != data["train"].fingerprint
                or state["validation_fingerprint"] != data["val"].fingerprint
                or (shared and (state["identity"]["name"] != "shared" or state["step"] != stages(cfg)["shared"]["steps"]))):
            raise ValueError("Incorrect parent checkpoint for the retraining stage")
    if name in ("b0", "d1"):
        objective = "paired_epsilon_and_variance"
    else:
        objective = "epsilon_mse"
    return dict(name=name, profile=cfg["profile"], train=data["train"].fingerprint,
                model=cfg["diffusion"]["model"], params=params, objective=objective,
                pairs=None if name == "shared" else pair_info["sha256"],
                source=file_hash(source) if source else None, torch=str(torch.__version__),
                bf16=name == "shared" and device.type == "cuda", fused=name not in ("b0", "d1") and device.type == "cuda",
                code={Path(f).stem: file_hash(f) for f in
                      (__file__, resources.__file__, path.__file__, clean_training.__file__, diffusion.__file__,
                       bridge.__file__, asc_supervision.__file__)})


def verify_checkpoint(pathname, expected, data):
    state = torch.load(pathname, map_location="cpu", weights_only=True)
    if (state.get("format") != "advpur_diffusion_v1" or state.get("identity") != expected
            or state.get("profile") != expected["profile"] or state.get("model_config") != expected["model"]
            or state.get("data_fingerprint") != data["train"].fingerprint
            or state.get("validation_fingerprint") != data["val"].fingerprint):
        raise ValueError("Different model, input pairs, source checkpoint or training configuration")
    spec = expected["params"]
    step = state["step"]
    if (step <= 0 or step > spec["steps"] or step % spec["save_every"]
            or [r["step"] for r in state["trace"]] != list(range(spec["log_every"], step+1, spec["log_every"]))
            or state["ema_digest"] != tensor_digest(state["ema_state_dict"].values())
            or state["weights_digest"] != tensor_digest(state["state_dict"].values())
            or any(not w.isfinite().all() for w in state["ema_state_dict"].values())):
        raise ValueError("Incomplete or corrupted training snapshot")
    return state


def train(cfg, data, pair_info, device, name, source, root):
    """Train to the historical fixed budget, reusing only a fully verified snapshot."""
    spec = identity(cfg, name, data, pair_info, source, device)
    settings = spec["params"]
    seed, steps, interval, period = (settings[k] for k in ("seed", "steps", "save_every", "log_every"))
    if steps % interval or interval % period:
        raise ValueError("Training and reporting must end on a checkpoint boundary")
    folder = root/name
    last = folder/"last.pt"
    meta = folder/"training.json"
    if meta.exists() and read_json(meta)["identity"] != spec:
        raise ValueError("Training folder already belongs to a different experiment")
    if spec["bf16"] and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The shared recipe requires bfloat16")
    previous = verify_checkpoint(last, spec, data) if last.exists() else None
    start = previous["step"] if previous is not None else 0
    if meta.exists():
        saved = read_json(meta)
        if (saved["step"] > start or (start and saved["step"] == start and saved["sha256"] != file_hash(last))):
            raise ValueError("Recorded training snapshot has changed")
        if start == steps and saved["step"] == steps:
            print(name, "verified", steps, flush=True)
            return last
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    conf = copy.deepcopy(cfg)
    conf["diffusion"]["checkpoint"] = str(source) if source else None
    model, process, info = diffusion.load_diffusion(conf, device, trainable=True)
    if info["sha256"] != spec["source"] or process.num_timesteps != 1000:
        raise ValueError("Incorrect starting weights or diffusion schedule")
    model.train(not name.startswith("direct75"))
    params = list(model.parameters())
    if cfg["profile"] != "smoke" and sum(p.numel() for p in params) != 23777218:
        raise ValueError("Unexpected U-Net capacity")
    shadow = copy.deepcopy(model).eval().requires_grad_(False)
    ema, current = list(shadow.parameters()), [p.detach() for p in params]
    optimizer = torch.optim.AdamW(params, lr=settings["lr"], weight_decay=0., fused=spec["fused"])
    draws = Draws(name, settings, data["train"], process, device)
    stamp = dict(initial=tensor_digest(params), **draws.stamp)
    trace = []
    elapsed = 0.
    if previous is not None:
        if any(previous["stamp"][k] != v for k, v in stamp.items()):
            raise ValueError("Changed initialization or batch order")
        stamp = previous["stamp"]
        model.load_state_dict(previous["state_dict"], strict=True)
        shadow.load_state_dict(previous["ema_state_dict"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        draws.restore(previous["streams"])
        trace = previous["trace"]
        elapsed = trace[-1]["seconds"]
        del previous
    begin = time.monotonic()
    total = torch.zeros(5, device=device)
    print("training", name, start, "->", steps, stamp, flush=True)
    for step in range(start+1, steps+1):
        items = draws.inputs(step)
        if step == 1:
            stamp["first_inputs"] = tensor_digest(items)
            if name == "shared":
                stamp["first_noise"] = tensor_digest([items[2]])
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = draws.objective(model, items, spec["bf16"])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, current, 1-settings["ema"])
            total += torch.stack((loss, *metrics, grad))
        if step % period == 0:
            values = (total/period).tolist()
            if not all(math.isfinite(v) for v in values) or min(values[0], values[4]) <= 0:
                raise FloatingPointError(f"Invalid training state in {name} at {step}")
            row = dict(step=step, loss=values[0], main=values[1], auxiliary=values[2], time_index=values[3],
                       gradient=values[4], seconds=round(elapsed+time.monotonic()-begin, 3),
                       peak_mib=torch.cuda.max_memory_reserved(device)//2**20 if device.type == "cuda" else 0)
            total.zero_()
            trace.append(row)
            atomic_json(folder/"trace.json", trace)
            if step == period or step % interval == 0:
                print(name, step, round(row["loss"], 7), row["seconds"], "s", row["peak_mib"], "MiB", flush=True)
        if step % interval == 0:
            payload = dict(format="advpur_diffusion_v1", profile=cfg["profile"], method="diffpure",
                           run_id=name+"_"+json_hash(spec)[:12], model_config=spec["model"],
                           training_task="linear_retraining", identity=spec, step=step, stamp=stamp,
                           data_fingerprint=data["train"].fingerprint, validation_fingerprint=data["val"].fingerprint,
                           state_dict=model.state_dict(), ema_state_dict=shadow.state_dict(),
                           optimizer=optimizer.state_dict(), streams=draws.state(), trace=trace,
                           weights_digest=tensor_digest(model.state_dict().values()),
                           ema_digest=tensor_digest(shadow.state_dict().values()))
            if tensor_digest(ema) == stamp["initial"]:
                raise ValueError("EMA has not changed")
            digest = save_tensor(last, payload)
            atomic_json(meta, dict(identity=spec, step=step, stamp=stamp, sha256=digest, ema=payload["ema_digest"],
                                   stream_digests={k: tensor_digest([v]) for k, v in payload["streams"].items()}))
    if start == steps:
        # Recovery after interruption between the two atomic file replacements.
        atomic_json(meta, dict(identity=spec, step=steps, stamp=stamp, sha256=file_hash(last),
                               ema=tensor_digest(shadow.state_dict().values()),
                               stream_digests={k: tensor_digest([v]) for k, v in draws.state().items()}))
    atomic_json(folder/"trace.json", trace)
    final = verify_checkpoint(last, spec, data)
    if final["step"] != steps or final["ema_digest"] != read_json(meta)["ema"]:
        raise ValueError("Training stopped before the requested budget")
    return last
