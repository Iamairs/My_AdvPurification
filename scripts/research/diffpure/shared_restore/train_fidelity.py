"""Train controlled variants for image fidelity, response transfer and a weakened-correction test."""
import argparse
import copy
import math
import time

import torch

import study as s
import train_signal as signal
import train_joint as first
import graph_step
from advpur.research.diffpure.shared_restore import fidelity

ROOT = s.ROOT/"fidelity"
DEST = s.DOC/"fidelity"
STEPS = signal.STEPS
SEED = signal.SEED
RECIPES = {
    # source, target-region weight, feature angle, clean probability, 80%-edit probability
    "region": ("early", .50, 1.5, 0., 0.),
    "soft": ("early", .50, .40, .25, 0.),
    "path": ("early", .50, .40, .10, .15),
    "self": ("self", .50, .40, .10, .15),
    "off": ("none", .50, .40, .10, .15),
    "full": ("self", .50, .40, .25, .35),
    "gentle": ("self", 1., .40, .1, .10),
    "unweighted": ("self", 0., .40, .10, .15),
}


def name(mode, seed=SEED, initial=first.SEED):
    return f"fidelity_{mode}_{seed}_from_{initial}"


def config(meta, mode, old, seed=SEED, initial=first.SEED):
    cfg = signal.config(meta, "two", old, seed, initial)
    source, weight, angle, dist, weakened = RECIPES[mode]
    cfg.update(mode=mode, objective=dict(source=source, vector=.25, epsilon=.5, angle=angle,
               region=weight, distribution=dist, attenuated=weakened, fraction=.80, temperature=2.))
    cfg["code"].update(s.signatures(__file__, fidelity.__file__))
    return cfg


def file(run, cfg, step):
    return ROOT/run/f"ema_{step}.pt", [s.json_hash(cfg), "ema", step]


def load_net(spec, run, device, step=STEPS):
    record = s.read(DEST/run/f"ema_{step}.json")
    cfg = s.read(DEST/run/"protocol.json")
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]["sha256"]
    expected = config(first.data.metadata("train"), cfg["mode"], old, cfg["seed"], cfg["initial"])
    if cfg != expected or name(cfg["mode"], cfg["seed"], cfg["initial"]) != run:
        raise ValueError("Different fidelity training protocol")
    model, identity = first.load_net(spec, cfg["base"], device)
    if identity != cfg["start"] or record["initial"] != identity["parameters"]:
        raise ValueError("Different parent weights")
    path, key = file(run, cfg, step)
    checkpoint = s.load(path, key)
    model.load_state_dict(checkpoint["model"], strict=True)
    if (s.ct.fingerprint(model.parameters()) != record["parameters"] or s.sha(path) != record["sha256"]
            or s.json_hash(cfg) != record["protocol"] or checkpoint["step"] != step or record["step"] != step):
        raise ValueError("Invalid fidelity weights")
    return model.eval().requires_grad_(False), record


def fit(spec, cfg, arrays, device):
    run = name(cfg["mode"], cfg["seed"], cfg["initial"])
    dest = DEST/run
    s.paths.write_once(dest/"protocol.json", cfg)
    images, targets, readers, old_id = arrays
    if old_id != cfg["old"] or cfg["teacher"] != spec["classifier"]["sha256"]:
        raise ValueError("Teacher mismatch")
    fingerprint = s.ct.fingerprint([targets])
    if (dest/"complete.json").exists():
        for step in signal.EVAL:
            load_net(spec, run, device, step)
        done = s.read(dest/"complete.json")
        if done["targets"] != fingerprint or s.sha(dest/"trace.csv") != done["trace"]:
            raise ValueError("Changed training target or trace")
        return
    model, parent = first.load_net(spec, cfg["base"], device)
    if parent != cfg["start"]:
        raise ValueError("Mismatched continuation")
    model.train().requires_grad_(True)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = tuple(model.parameters())
    shadow, live = list(avg.parameters()), [p.detach() for p in params]
    opt = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=cfg["lr"]),
                             dict(params=list(model.semantic.parameters())+list(model.condition.parameters()),
                                  lr=cfg["head_lr"])], weight_decay=cfg["decay"], fused=True)
    rng = torch.Generator(device="cpu")

    def get(step):
        return first.draw(cfg, rng, step, images, targets, device)

    # A short, deterministic continuation. An interrupted attempt can be replayed
    # from its common parent; any earlier saved EMA must match bit for bit.
    a, b = get(1), get(2)
    engine = graph_step.Gradients(fidelity.objective, model, readers, a, cfg["objective"], device, b)
    checks = [engine.validate(batch) for batch in (a, b)]
    speed = engine.profile(b)
    s.capture.atomic_json(dest/"engine.json", dict(graph=True, checks=checks, milliseconds=speed,
                          protocol=s.json_hash(cfg)))
    print(run, checks, "graph ms", speed, s.gpu_memory(device), flush=True)
    started, totals, rows = time.monotonic(), torch.zeros(7, device=device), []
    for step in range(1, STEPS+1):
        phase = min(1., step/100)*(.2+.4*(1+math.cos(math.pi*step/STEPS)))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = cfg["lr"]*phase, cfg["head_lr"]*phase
        metrics = engine.backward(get(step))
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, live, 1-cfg["ema"])
            totals[:6].add_(metrics)
            totals[6].add_(norm)
        if step % 100 == 0:
            values = (totals/100).tolist()
            if not all(math.isfinite(v) for v in values) or not 0 < values[0] < 30:
                raise ValueError("Nonfinite training result")
            rows.append(dict(step=step, loss=values[0], pixel=values[1], epsilon=values[2],
                             vector=values[3], responses=values[4], region=values[5],
                             preclip=values[6], lr=cfg["lr"]*phase))
            totals.zero_()
        if step in signal.EVAL:
            path, key = file(run, cfg, step)
            if not s.valid(path, key):
                s.save(path, dict(step=step, model=avg.state_dict()), key)
            else:
                stored = s.load(path, key)["model"]
                torch.testing.assert_close({k: v.cpu() for k, v in avg.state_dict().items()}, stored, rtol=0, atol=0)
            record = dict(protocol=s.json_hash(cfg), step=step, parameters=s.ct.fingerprint(avg.parameters()),
                          sha256=s.sha(path), initial=parent["parameters"], count=sum(p.numel() for p in params))
            s.paths.write_once(dest/f"ema_{step}.json", record)
        if step % signal.SAVE == 0:
            s.write_rows(dest/"trace.csv", rows)
            print(run, step, *(round(v, 5) for v in values[:6]), round(time.monotonic()-started, 1),
                  s.gpu_memory(device), flush=True)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(cfg), trace=s.sha(dest/"trace.csv"),
                                                  targets=fingerprint, steps=STEPS, pairs=first.BATCH*STEPS))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("modes", nargs="+", choices=RECIPES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--initial", type=int, default=first.SEED)
    args = p.parse_args()
    settings = s.setup(args.device)
    torch.cuda.set_per_process_memory_fraction(.34, args.device)
    inputs = first.data.metadata("train")
    aligned = signal.training(settings, inputs, args.device)
    for scheme in args.modes:
        description = config(inputs, scheme, aligned[-1], args.seed, args.initial)
        fit(settings, description, aligned, args.device)
