"""Paired-path follow-up. Match the first-stage self-conditioned control and its exact draws."""
import argparse
import copy
import gc
import math
import time

import torch

import isolate
import graph_step
import study as s
import train_joint as first
import train_signal
from advpur.research.diffpure.shared_restore import trajectory as flow


ROOT, DEST = s.ROOT/"trajectory", s.DOC/"trajectory"
SEED, STEPS = isolate.SEED, isolate.STEPS
PLAN = s.DOC.parent/"配对路径补充方案.md"


def name(mode):
    if mode not in flow.MODES:
        raise ValueError("Invalid trajectory mode")
    return f"trajectory_{mode}_{SEED}"


def config(meta, mode, old):
    name(mode)
    ref = isolate.config(meta, "low", old)
    return dict(ref, mode=mode, levels=list(flow.LEVELS), plan=s.sha(PLAN),
                control=s.json_hash(ref), code=dict(ref["code"], **s.signatures(__file__, flow.__file__)))


def file(cfg):
    return ROOT/name(cfg["mode"])/"ema.pt", [s.json_hash(cfg), STEPS, "ema"]


def load_net(spec, mode, device):
    dest = DEST/name(mode)
    cfg, done = [s.read(dest/k) for k in ("protocol.json", "complete.json")]
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]["sha256"]
    if cfg != config(first.data.metadata("train"), mode, old) or done["protocol"] != s.json_hash(cfg):
        raise ValueError("Trajectory configuration changed")
    path, key = file(cfg)
    clean = s.dual.fetch(spec, "train", "clean")["deep"][:, 0]
    net = isolate.build(spec, cfg, clean, device)
    if s.ct.fingerprint(net.parameters()) != done["initial"]:
        raise ValueError("Different initialization")
    saved = s.load(path, key)
    net.load_state_dict(saved["model"], strict=True)
    if (done["sha256"] != s.sha(path) or saved["step"] != done["step"] or done["step"] != STEPS
            or s.sha(dest/"trace.csv") != done["trace"] or s.ct.fingerprint(net.parameters()) != done["parameters"]):
        raise ValueError("Corrupt path checkpoint")
    return net.requires_grad_(False).eval(), done


def levels(step):
    # Independent generator. No effect on the original crop, pair, teacher or noise draws.
    rng = torch.Generator(device="cpu").manual_seed(7740000+step)
    base = torch.tensor(flow.LEVELS).repeat(first.BATCH//4)
    return base[torch.randperm(len(base), generator=rng)]


def prepare(model, cfg):
    scale = flow.schedule(model)
    weights = model.alpha.new_tensor([scale.get(k, 0.) for k in range(17)])
    return dict(mode=cfg["mode"], loss=cfg["objective"], scales=weights)


def train(spec, cfg, data, device):
    run, mode = name(cfg["mode"]), cfg["mode"]
    dest = DEST/run
    s.paths.write_once(dest/"protocol.json", cfg)
    images, targets, readers, other = data
    control = s.read(isolate.DEST/isolate.name("low")/"complete.json")
    target_hash = s.ct.fingerprint([targets])
    if (target_hash != control["targets"] or cfg["old"] != other or cfg["control"] != control["protocol"]
            or cfg["teacher"] != spec["classifier"]["sha256"]):
        raise ValueError("Not the same paired objective or dataset")
    if (dest/"complete.json").exists():
        load_net(spec, mode, device)
        return
    model = isolate.build(spec, cfg, targets[:, :512].contiguous(), device).requires_grad_(True).train()
    initial = s.ct.fingerprint(model.parameters())
    if initial != control["initial"]:
        raise ValueError("Expected the identical 42026 and head initialization")
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = tuple(model.parameters())
    shadow, live = list(avg.parameters()), [p.detach() for p in params]
    optimizer = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=cfg["lr"]),
        dict(params=list(model.semantic.parameters())+list(model.condition.parameters()), lr=cfg["head_lr"])],
        weight_decay=cfg["weight_decay"], fused=True)
    options = prepare(model, cfg)
    # Copy all level assignments once to avoid a host-device synchronization on every step.
    assignment = torch.stack([levels(i) for i in range(1, STEPS+1)]).to(device)
    rng = torch.Generator(device="cpu")
    def draw(step):
        batch = first.draw(cfg, rng, step, images, targets, device)
        return (*batch, assignment[step-1])
    a, b = draw(1), draw(2)
    engine = graph_step.Gradients(flow.objective, model, readers, a, options, device, b)
    checks = [engine.validate(t) for t in (a, b)]
    speed = engine.profile(b)
    print(run, initial[:12], speed, checks, flush=True)
    s.capture.atomic_json(dest/"engine.json", dict(protocol=s.json_hash(cfg), checks=checks,
                          milliseconds=speed, scales=options["scales"].tolist()))
    totals = torch.zeros(7, device=device)
    rows, start = [], time.monotonic()
    for step, batch in enumerate(isolate.batches(cfg, images, targets, device), 1):
        inputs = (*batch, assignment[step-1])
        if step <= 2:
            torch.testing.assert_close(inputs, (a, b)[step-1], atol=0, rtol=0)
        phase = min(1., step/200)*(.2+.4*(1+math.cos(math.pi*step/STEPS)))
        optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = cfg["lr"]*phase, cfg["head_lr"]*phase
        stats = engine.backward(inputs)
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_norm"])
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, live, 1-cfg["ema"])
            totals[:6].add_(stats)
            totals[6].add_(norm)
        if step % 100 == 0:
            values = (totals/100).tolist()
            if not all(math.isfinite(v) for v in values) or not 0 < values[0] < 100:
                raise ValueError("Nonfinite or divergent training")
            rows.append(dict(step=step, loss=values[0], pixel=values[1], epsilon=values[2], vector=values[3],
                             response=values[4], region=values[5], preclip=values[6], lr=cfg["lr"]*phase))
            totals.zero_()
        if step % 500 == 0:
            s.write_rows(dest/"trace.csv", rows)
            print(run, step, round(values[0], 5), round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    path, key = file(cfg)
    if not s.valid(path, key):
        s.save(path, dict(step=STEPS, model=avg.state_dict()), key)
    stored = s.load(path, key)
    torch.testing.assert_close({k: v.cpu() for k, v in avg.state_dict().items()}, stored["model"], atol=0, rtol=0)
    done = dict(protocol=s.json_hash(cfg), step=STEPS, parameters=s.ct.fingerprint(avg.parameters()),
                sha256=s.sha(path), initial=initial, count=sum(p.numel() for p in params), targets=target_hash,
                trace=s.sha(dest/"trace.csv"), control=cfg["control"])
    s.paths.write_once(dest/"complete.json", done)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("modes", nargs="+", choices=flow.MODES)
    args = p.parse_args()
    settings = s.setup(args.device)
    torch.cuda.set_per_process_memory_fraction(.34, args.device)
    meta = first.data.metadata("train")
    aligned = train_signal.training(settings, meta, args.device)
    for mode in args.modes:
        train(settings, config(meta, mode, aligned[-1]), aligned, args.device)
        gc.collect()
        torch.cuda.empty_cache()
