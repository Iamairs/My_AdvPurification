"""Matched training with paired states and a student rollout intervention."""
from __future__ import annotations

import argparse
import copy
import gc
import math
import time

import torch
from torch import nn

import experiment as ex
from experiment import s, path, ROOT, DOC, DEVICE, TEMP

STEPS, BATCH, SEED, SAVE = 4000, 8, 28172, 500


class Regression(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, state, time):
        return self.backbone(state, time)[:, :1]


def objective(model, teacher, pack, weights, amp):
    state, t, target = pack
    error = (model(state, t)-target).square().flatten(1).mean(1)
    loss = error.mean()
    metrics = [loss, error[:-BATCH//4].mean(), error[-BATCH//4:].mean(), target.square().mean()]
    return loss, torch.stack(metrics).detach()


def settings(group, level, schedule, identity, manifest, draws):
    return dict(group=group, level=level, ticks=schedule.grid, source=identity, data=manifest, seed=SEED,
                epochs=None, steps=STEPS, batch=BATCH, lr=1e-5, ema=.997, adamw_decay=0., max_norm=1.,
                fields="per_step_CUDA_seed+10000+step", order=s.ct.fingerprint(draws), precision="float32",
                objective="epsilon_mse_to_paired_clean", roll_steps=STEPS//2 if group == "roll75" else 0,
                clean_slots=BATCH if group == "clean" else BATCH//4 if group.endswith("75") else 0,
                train_classifier=False, torch=str(torch.__version__), start=s.SEED,
                code=s.signatures(__file__, ex.__file__, path.__file__, ex.graph_step.__file__,
                                  ex.replay.__file__, s.diffusion.__file__, ex.data.__file__))


def weights(group, level):
    return ROOT/"train"/ex.key(group, level)/"ema.pt"


def load(shared, identity, group, level):
    if group == "prior":
        return identity["checkpoint"]
    if group in ex.HISTORICAL:
        return ex.old_weights(shared.purifier.model, group)
    folder = DOC/"train"/ex.key(group, level)
    cfg, done = (s.read(folder/(item+".json")) for item in ("protocol", "complete"))
    f = weights(group, level)
    if (cfg["source"] != identity or cfg["group"] != group or cfg["level"] != level or cfg["steps"] != STEPS
            or cfg["code"]["train_bridge"] != s.sha(__file__) or cfg["code"]["path"] != s.sha(path.__file__)
            or s.json_hash(cfg) != done["protocol"] or done["sha256"] != s.sha(f)
            or s.sha(folder/"trace.csv") != done["trace"]):
        raise ValueError("Invalid training provenance")
    state = s.load(f, [done["protocol"], "ema"])
    shared.purifier.model.load_state_dict(state["ema"], strict=True)
    if (state["step"] != STEPS or done["ema"] != s.ct.fingerprint(shared.purifier.model.parameters())
            or done["ema"] == identity["ema"]):
        raise ValueError("Stale training weights")
    return done["sha256"]


def train(shared, identity, group, level, training, smoke=False):
    data, manifest = training
    board = path.Schedule(shared.purifier.process, level)
    draws = path.grid_draws(manifest["n"], STEPS, BATCH, SEED)
    cfg = settings(group, level, board, identity, manifest, draws)
    run = ex.key(group, level)
    folder = DOC/"train"/run
    tag = s.json_hash(cfg)
    if not smoke:
        s.paths.write_once(folder/"protocol.json", cfg)
        if (folder/"complete.json").exists():
            load(shared, identity, group, level)
            print("verified", run, flush=True)
            return
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    clean, observed = data["raw"].to(DEVICE), data["raw_current"].to(DEVICE)
    model = Regression(shared.purifier.model).eval().requires_grad_(True)
    parameters = list(model.parameters())
    if (s.ct.fingerprint(parameters) != identity["ema"] or any(p.requires_grad for p in shared.classifier.parameters())
            or any(p.requires_grad for p in shared.reader.parameters())):
        raise ValueError("Incorrect initialization or unfrozen reader")
    shadow = copy.deepcopy(model.backbone).eval().requires_grad_(False)
    ema = list(shadow.parameters())
    current = [p.detach() for p in parameters]
    opt = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["adamw_decay"], fused=True)
    previous = TEMP/"resume"/(run+".pt")
    history = []
    begin, elapsed, extra = 0, 0., 0
    if not smoke and previous.exists():
        record = s.load(previous, [tag])
        begin, history, elapsed = record["step"], record["trace"], record["elapsed"]
        if begin % SAVE or not history or history[-1]["step"] != begin:
            raise ValueError("Truncated checkpoint")
        model.load_state_dict(record["net"])
        shadow.load_state_dict(record["ema"])
        opt.load_state_dict(record["optimizer"])
        extra = record["extra"]
        del record
    print("start", run, begin, "trainable", sum(p.numel() for p in parameters), flush=True)
    predict = ex.make_runner(model.backbone, BATCH) if group == "roll75" else model
    ids, times, states = draws
    ids = ids.to(DEVICE)

    def inputs(step):
        indices = ids[step-1]
        rng = torch.Generator(device=DEVICE).manual_seed(SEED+10000+step)
        noise = torch.randn((BATCH, 1, 128, 128), generator=rng, device=DEVICE)
        return path.training_pair(predict, board, group, clean[indices], observed[indices], noise,
                                  int(times[step-1]), bool(states[step-1]))

    engine = None
    if begin < STEPS:
        first, second = inputs(1), inputs(2)
        try:
            engine = ex.graph_step.Gradients(objective, model, None, first, None, DEVICE, second)
            print("gradient replay", [engine.validate(x) for x in (first, second)], flush=True)
        except (ValueError, AssertionError, RuntimeError) as err:
            engine = None
            opt.zero_grad(set_to_none=True)
            print("eager fallback", str(err)[:300], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    metrics = torch.zeros(5, device=DEVICE)
    start = time.monotonic()
    report = 6 if smoke else 100
    for step in range(begin+1, 7 if smoke else STEPS+1):
        pack = inputs(step)
        if group == "roll75" and states[step-1]:
            extra += int(times[step-1])
        if engine is None:
            opt.zero_grad(set_to_none=True)
            loss, scores = objective(model, None, pack, None, False)
            loss.backward()
        else:
            scores = engine.backward(pack)
        norm = nn.utils.clip_grad_norm_(parameters, cfg["max_norm"])
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, current, 1-cfg["ema"])
            metrics[:4] += scores
            metrics[4] += norm
            if step in (3, 100, STEPS) and group == "roll75":
                z, t, _ = pack
                torch.testing.assert_close(predict(z, t), model(z, t), rtol=0, atol=0)
        if step % report == 0:
            values = (metrics/report).tolist()
            if not all(math.isfinite(z) for z in values) or min(values[0], values[4]) <= 0:
                raise ValueError(f"Unstable fit at {step}: {values}")
            metrics.zero_()
            seconds = elapsed+time.monotonic()-start
            history.append(dict(step=step, loss=values[0], main=values[1], auxiliary=values[2], energy=values[3],
                                grad=values[4], rollout_forwards=extra, seconds=round(seconds, 3),
                                reserved_mib=s.gpu_memory(DEVICE)))
            if step == report or step % SAVE == 0:
                print(run, step, round(values[0], 5), round(seconds, 2), "s", s.gpu_memory(DEVICE), "MiB", flush=True)
        if not smoke and step % SAVE == 0:
            s.write_rows(folder/"trace.csv", history)
            s.save(previous, dict(step=step, trace=history, net=model.state_dict(), ema=shadow.state_dict(),
                                  optimizer=opt.state_dict(), elapsed=seconds, extra=extra), [tag])
    if s.ct.fingerprint(ema) == identity["ema"]:
        raise ValueError("Weights did not change")
    if smoke:
        return
    if extra != (STEPS//40*sum(range(20)) if group == "roll75" else 0):
        raise ValueError("Unexpected rollout count")
    dest = weights(group, level)
    if not s.valid(dest, [tag, "ema"]):
        s.save(dest, dict(step=STEPS, ema=shadow.state_dict()), [tag, "ema"])
    info = dict(protocol=tag, ema=s.ct.fingerprint(ema), sha256=s.sha(dest), step=STEPS,
                replay=engine is not None, trace=s.sha(folder/"trace.csv"), peak_mib=s.gpu_memory(DEVICE),
                seconds=history[-1]["seconds"], extra_forward_batches=extra,
                gpu_uuid=ex.os.environ["CUDA_VISIBLE_DEVICES"], samples_per_step=BATCH)
    s.paths.write_once(folder/"complete.json", info)
    load(shared, identity, group, level)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, required=True, choices=(20, 40, 120))
    parser.add_argument("--groups", nargs="+", choices=path.GROUPS, default=path.GROUPS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    spec = ex.setup()
    training = ex.train_manifest(spec)
    for group in args.groups:
        shared, identity = s.model(spec, DEVICE)
        train(shared, identity, group, args.level, training, args.smoke)
        del shared
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
