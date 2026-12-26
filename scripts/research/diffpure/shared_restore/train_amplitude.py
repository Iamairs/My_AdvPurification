"""Paired amplitude controls matched to the existing shift_equivariant run."""
import argparse
import copy
import gc
import math
import time

import torch

import graph_step
import isolate
import study as s
import train_signal
import train_translation as baseline
from advpur.research.diffpure.shared_restore import amplitude as amp


ROOT, DEST = s.ROOT/"amplitude", s.DOC/"amplitude"
PLAN = s.DOC.parent/"变强度保真补充方案.md"
STEPS = baseline.STEPS
CONTROL = "equivariant"
VIEWS = ("clean", "pgd", "old", "color0")


def name(mode):
    amp.settings(mode)
    return f"amp_{mode}_{baseline.SEED}"


def config(meta, mode, old):
    control = baseline.config(meta, CONTROL, old)
    if tuple(control["views"]) != VIEWS or control["batch"] != 8 or control["steps"] != STEPS:
        raise ValueError("The fixed pairs have changed")
    objective = dict(control["objective"], amplitude=amp.settings(mode))
    code = s.signatures(__file__, amp.__file__, amp.interventions.__file__)
    return dict(control, mode=mode, objective=objective, base_shift=s.json_hash(control),
                plan=s.sha(PLAN), code={**control["code"], **code})


def file(cfg):
    return ROOT/name(cfg["mode"])/"ema.pt", [s.json_hash(cfg), STEPS, "ema"]


def load_net(spec, mode, device):
    dest = DEST/name(mode)
    cfg, done = [s.read(dest/k) for k in ("protocol.json", "complete.json")]
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]["sha256"]
    if (cfg != config(baseline.first.data.metadata("train"), mode, old)
            or done["protocol"] != s.json_hash(cfg)):
        raise ValueError("Incompatible scale training protocol")
    teacher = s.dual.fetch(spec, "train", "clean")["deep"][:, 0]
    net = isolate.build(spec, cfg, teacher, device)
    kernels = amp.translation.boundary(net, True)
    if (s.ct.fingerprint(net.parameters()) != done["initial"] or s.json_hash(kernels) != done["layers"]
            or s.ct.fingerprint([baseline.shifts(True)]) != done["shifts"]
            or s.ct.fingerprint([amp.scales(mode, STEPS)]) != done["scales"]):
        raise ValueError("Different initialization, image translations or scale schedule")
    path, key = file(cfg)
    ema = s.load(path, key)
    net.load_state_dict(ema["model"], strict=True)
    if (done["sha256"] != s.sha(path) or ema["step"] != done["step"] or done["step"] != STEPS
            or s.sha(dest/"trace.csv") != done["trace"] or s.ct.fingerprint(net.parameters()) != done["parameters"]
            or s.sha(dest/"engine.json") != done["engine"]):
        raise ValueError("Invalid scale model")
    return net.requires_grad_(False).eval(), done


def train(spec, cfg, data, device):
    mode = cfg["mode"]
    run = name(mode)
    dest = DEST/run
    s.paths.write_once(dest/"protocol.json", cfg)
    images, targets, readers, other = data
    ref = s.read(isolate.DEST/isolate.name("low")/"complete.json")
    target_hash = s.ct.fingerprint([targets])
    if (target_hash != ref["targets"] or cfg["old"] != other or cfg["control"] != ref["protocol"]
            or cfg["teacher"] != spec["classifier"]["sha256"]):
        raise ValueError("Unmatched teacher or input pairs")
    if (dest/"complete.json").exists():
        load_net(spec, mode, device)
        print("verified", run, flush=True)
        return
    model = isolate.build(spec, cfg, targets[:, :512].contiguous(), device).requires_grad_(True).train()
    layers = amp.translation.boundary(model, True)
    initial = s.ct.fingerprint(model.parameters())
    if initial != ref["initial"] or sum(p.numel() for p in model.parameters()) != ref["count"]:
        raise ValueError("Mismatched parameters")
    shifts = baseline.shifts(True).to(device)
    scales = amp.scales(mode, STEPS).to(device)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = tuple(model.parameters())
    shadow, live = list(avg.parameters()), [p.detach() for p in params]
    optimizer = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=cfg["lr"]),
        dict(params=list(model.semantic.parameters())+list(model.condition.parameters()), lr=cfg["head_lr"])],
        weight_decay=cfg["weight_decay"], fused=True)
    rng = torch.Generator(device="cpu")
    def draw(step):
        batch = baseline.first.draw(cfg, rng, step, images, targets, device)
        return (*batch, shifts[step-1], scales[step-1])
    a, b = draw(1), draw(2)
    for batch in (a, b):
        x, truth = batch[0], batch[1][:len(batch[0])]
        y = amp.attenuate(x, truth, batch[-1])
        torch.testing.assert_close(y-truth, batch[-1]*(x-truth), rtol=0, atol=1e-7)
        torch.testing.assert_close(y[::2], x[::2], rtol=0, atol=0)
        torch.testing.assert_close(y[:2], truth[:2], rtol=0, atol=0)
    engine = graph_step.Gradients(amp.objective, model, readers, a, cfg["objective"], device, b)
    checks = [engine.validate(t) for t in (a, b)]
    speed = engine.profile(b)
    print(run, initial[:12], speed, checks, len(layers), flush=True)
    s.capture.atomic_json(dest/"engine.json", dict(protocol=s.json_hash(cfg), checks=checks, milliseconds=speed,
                          layers=layers, draws=s.ct.fingerprint([*a[:-2], *b[:-2]])))
    names = ("loss", "pixel", "epsilon", "vector", "response", "region", "outside", "preclip")
    totals = torch.zeros(len(names), device=device)
    rows, start = [], time.monotonic()
    for step, batch in enumerate(isolate.batches(cfg, images, targets, device), 1):
        inputs = (*batch, shifts[step-1], scales[step-1])
        if step <= 2:
            torch.testing.assert_close(inputs, (a, b)[step-1], atol=0, rtol=0)
        phase = min(1., step/200)*(.2+.4*(1+math.cos(math.pi*step/STEPS)))
        optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = cfg["lr"]*phase, cfg["head_lr"]*phase
        stats = engine.backward(inputs)
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["grad_norm"])
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, live, 1-cfg["ema"])
            totals[:-1].add_(stats)
            totals[-1].add_(norm)
        if step % 100 == 0:
            values = (totals/100).tolist()
            if not all(math.isfinite(v) for v in values) or not 0 < values[0] < 100:
                raise ValueError("Unstable loss")
            rows.append(dict(step=step, **dict(zip(names, values)), lr=cfg["lr"]*phase))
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
                trace=s.sha(dest/"trace.csv"), engine=s.sha(dest/"engine.json"), base_shift=cfg["base_shift"],
                shifts=s.ct.fingerprint([shifts]), scales=s.ct.fingerprint([scales]), layers=s.json_hash(layers))
    s.paths.write_once(dest/"complete.json", done)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("modes", nargs="+", choices=amp.MODES)
    args = p.parse_args()
    settings = s.setup(args.device)
    torch.cuda.set_per_process_memory_fraction(.34, args.device)
    meta = baseline.first.data.metadata("train")
    aligned = train_signal.training(settings, meta, args.device)
    for mode in args.modes:
        train(settings, config(meta, mode, aligned[-1]), aligned, args.device)
        gc.collect()
        torch.cuda.empty_cache()
