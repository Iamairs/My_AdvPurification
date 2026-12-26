"""Resume the same model with a controlled increase of image-response supervision on SOC train."""
import argparse
import copy
import math
import time

import torch

import study as s
import train_joint as first
import diagnostics as val
import graph_step
from advpur.research.diffpure.shared_restore import signal

ROOT = s.ROOT/"signal"
DEST = s.DOC/"signal"
SEED = 2631
STEPS = 3000
SAVE = 500
EVAL = (1000, STEPS)
# All comparisons start from the same feature EMA, including a continued training control.
RECIPES = {
    "continue": ("early", .15, 0.),
    "strong": ("early", 1.5, 0.),
    "two": ("early", .75, .75),
    "self": ("self", .75, .75),
    "off": ("none", .75, .75),
    "heavy": ("early", 2., 2.),
}


def name(mode, seed=SEED, initial=first.SEED):
    return f"signal_{mode}_{seed}_from_{initial}"


def config(meta, mode, old, seed=SEED, initial=first.SEED):
    if meta["split"] != "train":
        raise ValueError("Training samples only")
    base = first.name("feature", seed=initial)
    identity = s.read(first.DEST/base/f"ema_{first.STEPS}.json")
    source, a, b = RECIPES[mode]
    info = first.config(meta, "feature", "mixed", initial)
    return dict(base=base, mode=mode, seed=seed, initial=initial, steps=STEPS, batch=first.BATCH,
                standard=first.REGULARIZE, views=info["views"], train=info["train"],
                data=s.json_hash(meta), start=identity, old=old, teacher=info["teacher"],
                lr=1.2e-5, head_lr=4.e-5, ema=.995, decay=1e-4, clip=1.,
                objective=dict(source=source, vector=.25, epsilon=.5, responses=dict(current=a, other=b)),
                code=s.signatures(__file__, first.__file__, signal.__file__, graph_step.__file__,
                                  signal.joint.__file__, signal.local.__file__))


def file(run, cfg, step, final=False):
    key = [s.json_hash(cfg), "ema" if final else "restart", step]
    fname = f"ema_{step}.pt" if final else f"slot_{step//SAVE%2}.pt"
    return ROOT/run/fname, key


def load_net(spec, run, device, step=STEPS):
    cfg = s.read(DEST/run/"protocol.json")
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]["sha256"]
    expected = config(first.data.metadata("train"), cfg["mode"], old, cfg["seed"], cfg["initial"])
    if cfg != expected or name(cfg["mode"], cfg["seed"], cfg["initial"]) != run:
        raise ValueError("Different continuation protocol")
    model, identity = first.load_net(spec, cfg["base"], device)
    if identity != cfg["start"]:
        raise ValueError("Different parent EMA")
    path, key = file(run, cfg, step, True)
    checkpoint = s.load(path, key)
    model.load_state_dict(checkpoint["model"], strict=True)
    record = s.read(DEST/run/f"ema_{step}.json")
    if (s.ct.fingerprint(model.parameters()) != record["parameters"] or s.sha(path) != record["sha256"]
            or s.json_hash(cfg) != record["protocol"] or checkpoint["step"] != step or record["step"] != step):
        raise ValueError("Invalid signal parameters")
    return model.eval().requires_grad_(False), record


def start_step(run, cfg):
    for step in range(STEPS, 0, -SAVE):
        path, key = file(run, cfg, step)
        if path.is_file() and path.with_suffix(".json").exists() and s.read(path.with_suffix(".json"))["identity"] == key:
            if not s.valid(path, key):
                raise ValueError("Corrupt signal restart")
            return step
    return 0


@torch.no_grad()
def training(spec, meta, device):
    values, v = first.arrays(spec, meta)
    current = s.paths.classifier(spec, device).eval().requires_grad_(False)
    old, identity = val.previous(spec, device)
    clean = values[0]
    x = clean[:s.BS].to(device)
    for reader in (current, old):
        torch.testing.assert_close(signal.response(reader, x), s.tr.responses(reader, x)[1], rtol=0, atol=0)
    # The archived vectors used 48-query inference. Require identical decisions
    # and nearly collinear representations on all 2334 images after rebatching.
    replayed = torch.cat([signal.response(current, batch.to(device)).cpu() for batch in clean.split(s.BS)])
    if (not torch.isfinite(replayed).all() or torch.nn.functional.cosine_similarity(replayed, v).min() < .99999
            or not torch.equal(current.backbone.fc(v.to(device)).argmax(1),
                               current.backbone.fc(replayed.to(device)).argmax(1))):
        raise ValueError("Invalid training teacher responses")
    other = torch.cat([signal.response(old, batch.to(device)).cpu() for batch in clean.split(s.BS)])
    if v.shape != other.shape or not torch.isfinite(other).all():
        raise ValueError("Invalid second feature teacher")
    return values, torch.cat([v, other], dim=1), dict(current=current, other=old), identity


def fit(spec, cfg, arrays, device):
    run = name(cfg["mode"], cfg["seed"], cfg["initial"])
    dest = DEST/run
    s.paths.write_once(dest/"protocol.json", cfg)
    images, targets, readers, old_id = arrays
    if old_id != cfg["old"] or cfg["teacher"] != spec["classifier"]["sha256"]:
        raise ValueError("Teacher mismatch")
    fingerprint = s.ct.fingerprint([targets])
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

    begin = start_step(run, cfg)
    rows = []
    if begin:
        state = s.load(*file(run, cfg, begin))
        if state["targets"] != fingerprint or state["step"] != begin or state["rows"][-1]["step"] != begin:
            raise ValueError("Unmatched restart samples")
        model.load_state_dict(state["model"])
        avg.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        rows = state["rows"]
        del state
    if begin < STEPS:
        a, b = get(1), get(2)
        engine = graph_step.Gradients(signal.objective, model, readers, a, cfg["objective"], device, b)
        checks = [engine.validate(batch) for batch in (a, b)]
        speed = engine.profile(b)
        s.capture.atomic_json(dest/f"engine_{begin}.json", dict(graph=True, checks=checks, milliseconds=speed,
                              protocol=s.json_hash(cfg)))
        print(run, begin, checks, "graph ms", speed, s.gpu_memory(device), flush=True)
    started, totals = time.monotonic(), torch.zeros(6, device=device)
    for step in range(begin+1, STEPS+1):
        phase = min(1., step/100)*(.2+.4*(1+math.cos(math.pi*step/STEPS)))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = cfg["lr"]*phase, cfg["head_lr"]*phase
        metrics = engine.backward(get(step))
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, live, 1-cfg["ema"])
            totals[:5].add_(metrics)
            totals[5].add_(norm)
        if step % 100 == 0:
            values = (totals/100).tolist()
            if not all(math.isfinite(v) for v in values) or not 0 < values[0] < 30:
                raise ValueError("Nonfinite training result")
            rows.append(dict(step=step, loss=values[0], pixel=values[1], epsilon=values[2],
                             vector=values[3], responses=values[4], preclip=values[5], lr=cfg["lr"]*phase))
            totals.zero_()
        if step in EVAL:
            path, key = file(run, cfg, step, True)
            if not s.valid(path, key):
                s.save(path, dict(step=step, model=avg.state_dict()), key)
            record = dict(protocol=s.json_hash(cfg), step=step, parameters=s.ct.fingerprint(avg.parameters()),
                          sha256=s.sha(path), initial=parent["parameters"], count=sum(p.numel() for p in params))
            s.paths.write_once(dest/f"ema_{step}.json", record)
        if step % SAVE == 0:
            path, key = file(run, cfg, step)
            s.save(path, dict(step=step, model=model.state_dict(), ema=avg.state_dict(), opt=opt.state_dict(),
                              targets=fingerprint, rows=rows), key)
            s.write_rows(dest/"trace.csv", rows)
            print(run, step, *(round(v, 5) for v in values[:5]), round(time.monotonic()-started, 1),
                  s.gpu_memory(device), flush=True)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(cfg), trace=s.json_hash(rows),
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
    aligned = training(settings, inputs, args.device)
    for scheme in args.modes:
        description = config(inputs, scheme, aligned[-1], args.seed, args.initial)
        fit(settings, description, aligned, args.device)
