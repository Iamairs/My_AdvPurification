"""Paired retraining study isolating periodic convolutions and shifted input coordinates."""
import argparse
import copy
import gc
import math
import time

import torch

import graph_step
import isolate
import study as s
import train_joint as first
import train_signal
from advpur.research.diffpure.shared_restore import translation as tr


ROOT, DEST = s.ROOT/"translation", s.DOC/"translation"
SEED, STEPS = isolate.SEED, isolate.STEPS
PLAN = s.DOC.parent/"平移补充方案.md"
SHIFT_SEED = 260902


def name(mode):
    tr.settings(mode)
    return f"shift_{mode}_{SEED}"


def config(meta, mode, old):
    options = tr.settings(mode)
    baseline = isolate.config(meta, options["base"], old)
    return dict(baseline, mode=mode, strategy=options, shift_seed=SHIFT_SEED, plan=s.sha(PLAN),
                control=s.json_hash(baseline),
                code=dict(baseline["code"], **s.signatures(__file__, tr.__file__)))


def file(cfg):
    return ROOT/name(cfg["mode"])/"ema.pt", [s.json_hash(cfg), STEPS, "ema"]


def shifts(augment):
    rng = torch.Generator(device="cpu").manual_seed(SHIFT_SEED)
    values = torch.randint(0, 128, (STEPS, first.BATCH, 2), generator=rng)
    return values if augment else torch.zeros_like(values)


def load_net(spec, mode, device):
    dest = DEST/name(mode)
    cfg, done = [s.read(dest/k) for k in ("protocol.json", "complete.json")]
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]["sha256"]
    if cfg != config(first.data.metadata("train"), mode, old) or done["protocol"] != s.json_hash(cfg):
        raise ValueError("Different translation configuration")
    path, key = file(cfg)
    clean = s.dual.fetch(spec, "train", "clean")["deep"][:, 0]
    net = isolate.build(spec, cfg, clean, device)
    layers = tr.boundary(net, cfg["strategy"]["periodic"])
    if (s.ct.fingerprint(net.parameters()) != done["initial"] or s.json_hash(layers) != done["layers"]
            or s.ct.fingerprint([shifts(cfg["strategy"]["augment"])]) != done["shifts"]):
        raise ValueError("Different initialization or offsets")
    state = s.load(path, key)
    net.load_state_dict(state["model"], strict=True)
    if (done["sha256"] != s.sha(path) or state["step"] != done["step"] or done["step"] != STEPS
            or s.sha(dest/"trace.csv") != done["trace"] or s.ct.fingerprint(net.parameters()) != done["parameters"]
            or s.sha(dest/"engine.json") != done["engine"]):
        raise ValueError("Invalid translation checkpoint")
    return net.requires_grad_(False).eval(), done


def train(spec, cfg, data, device):
    mode, opt = cfg["mode"], cfg["strategy"]
    run = name(mode)
    dest = DEST/run
    s.paths.write_once(dest/"protocol.json", cfg)
    images, targets, readers, other = data
    ref = s.read(isolate.DEST/isolate.name(opt["base"])/"complete.json")
    target_hash = s.ct.fingerprint([targets])
    if (target_hash != ref["targets"] or cfg["old"] != other or cfg["control"] != ref["protocol"]
            or cfg["teacher"] != spec["classifier"]["sha256"]):
        raise ValueError("Unexpected data or targets")
    if (dest/"complete.json").exists():
        load_net(spec, mode, device)
        print("verified", run, flush=True)
        return
    model = isolate.build(spec, cfg, targets[:, :512].contiguous(), device).requires_grad_(True).train()
    layers = tr.boundary(model, opt["periodic"])
    initial = s.ct.fingerprint(model.parameters())
    if initial != ref["initial"] or sum(p.numel() for p in model.parameters()) != ref["count"]:
        raise ValueError("Expected the identical 42026 and head initialization")
    assignment = shifts(opt["augment"]).to(device)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = tuple(model.parameters())
    shadow, live = list(avg.parameters()), [p.detach() for p in params]
    optimizer = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=cfg["lr"]),
        dict(params=list(model.semantic.parameters())+list(model.condition.parameters()), lr=cfg["head_lr"])],
        weight_decay=cfg["weight_decay"], fused=True)
    rng = torch.Generator(device="cpu")
    def draw(step):
        batch = first.draw(cfg, rng, step, images, targets, device)
        return (*batch, assignment[step-1])
    a, b = draw(1), draw(2)
    for batch in (a, b):
        torch.testing.assert_close(tr.translate(tr.translate(batch[0], batch[-1]), -batch[-1]),
                                   batch[0], rtol=0, atol=0)
    engine = graph_step.Gradients(tr.objective, model, readers, a, cfg["objective"], device, b)
    checks = [engine.validate(t) for t in (a, b)]
    speed = engine.profile(b)
    print(run, initial[:12], speed, checks, len(layers), flush=True)
    s.capture.atomic_json(dest/"engine.json", dict(protocol=s.json_hash(cfg), checks=checks, milliseconds=speed,
                          layers=layers, draws=s.ct.fingerprint([*a[:-1], *b[:-1]])))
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
                raise ValueError("Unstable loss")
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
                trace=s.sha(dest/"trace.csv"), engine=s.sha(dest/"engine.json"), control=cfg["control"],
                shifts=s.ct.fingerprint([assignment]), layers=s.json_hash(layers))
    s.paths.write_once(dest/"complete.json", done)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("modes", nargs="+", choices=tr.MODES)
    args = p.parse_args()
    settings = s.setup(args.device)
    torch.cuda.set_per_process_memory_fraction(.34, args.device)
    meta = first.data.metadata("train")
    aligned = train_signal.training(settings, meta, args.device)
    for mode in args.modes:
        train(settings, config(meta, mode, aligned[-1]), aligned, args.device)
        gc.collect()
        torch.cuda.empty_cache()
