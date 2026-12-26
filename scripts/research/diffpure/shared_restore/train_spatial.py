"""One fixed encoder, one trainable diffusion decoder, six spatial input controls."""
import argparse
import copy
import gc
import math
import time

import torch

import graph_step
import isolate
import spatial_fit as fit
import study as s
import train_fidelity
import train_joint as first
import train_signal
from advpur.research.diffpure.shared_restore import spatial


ROOT, DEST = fit.ROOT, fit.DEST
SEED, STEPS = 2711, 3000
PARENT = "fidelity_soft_2631_from_2611"
PLAN = s.DOC.parent/"空间条件补充方案.md"


def name(mode):
    if mode not in spatial.MODES:
        raise ValueError("Unregistered spatial control")
    return f"grid_{mode}_{SEED}"


def config(meta, mode, old):
    name(mode)
    cfg = train_fidelity.config(meta, "soft", old)
    parent = s.read(train_fidelity.DEST/PARENT/"ema_3000.json")
    probes = s.read(DEST/"fit.json")
    if (s.read(s.DOC/"standalone"/"primary.json")["checkpoint"] != parent["parameters"]
            or s.json_hash(cfg) != parent["protocol"] or probes["train"]["ids"] != cfg["train"]):
        raise ValueError("Different source of the spatial condition")
    objective = dict(cfg["objective"], spatial=0. if mode == "continue" else .5, vector=0., source="pair")
    code = dict(cfg["code"], **s.signatures(__file__, fit.__file__, spatial.__file__, isolate.__file__))
    return dict(cfg, base=PARENT, start=parent, mode=mode, seed=SEED, steps=STEPS, head_lr=3e-4,
                plan=s.sha(PLAN), prediction=probes, objective=objective, code=code, train="decoder_and_projection",
                fit_ids=cfg["train"], same_draws=True, labels=False)


def file(cfg):
    return ROOT/name(cfg["mode"])/"ema.pt", [s.json_hash(cfg), STEPS, "ema"]


def build(spec, cfg, device):
    base, record = train_fidelity.load_net(spec, PARENT, device)
    maps = fit.load(spec)
    if record != cfg["start"] or cfg["prediction"] != fit.identity(spec):
        raise ValueError("Unexpected decoder or regression weights")
    torch.manual_seed(cfg["seed"])
    return spatial.SpatialCondition(base, *maps, cfg["mode"]).to(device).train_decoder()


def frozen(model):
    """Include the two ridge projections, feature heads, time embedding and interpolator."""
    return s.ct.fingerprint(v for k, v in model.state_dict().items() if not k.startswith(
        ("project.", "base.backbone.output_blocks.", "base.backbone.out.")))


def load_net(spec, mode, device):
    folder = DEST/name(mode)
    cfg, done = [s.read(folder/k) for k in ("protocol.json", "complete.json")]
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]["sha256"]
    if cfg != config(first.data.metadata("train"), mode, old) or done["protocol"] != s.json_hash(cfg):
        raise ValueError("Different spatial protocol")
    model = build(spec, cfg, device)
    if s.ct.fingerprint(model.parameters()) != done["initial"] or frozen(model) != done["frozen"]:
        raise ValueError("Different initialization")
    path, key = file(cfg)
    state = s.load(path, key)
    model.load_state_dict(state["model"], strict=True)
    if (done["sha256"] != s.sha(path) or state["step"] != done["step"] or done["step"] != STEPS
            or s.sha(folder/"trace.csv") != done["trace"] or s.sha(folder/"engine.json") != done["engine"]
            or s.ct.fingerprint(model.parameters()) != done["parameters"] or frozen(model) != done["frozen"]):
        raise ValueError("Invalid spatial checkpoint")
    return model.eval().requires_grad_(False), done


def train(spec, cfg, data, device):
    run, mode = name(cfg["mode"]), cfg["mode"]
    dest = DEST/run
    s.paths.write_once(dest/"protocol.json", cfg)
    images, targets, readers, other = data
    control = s.read(train_fidelity.DEST/PARENT/"complete.json")
    target_hash = s.ct.fingerprint([targets])
    if (target_hash != control["targets"] or cfg["old"] != other or cfg["start"]["protocol"] != control["protocol"]
            or cfg["teacher"] != spec["classifier"]["sha256"]):
        raise ValueError("Unexpected teacher supervision")
    if (dest/"complete.json").exists():
        _, current = load_net(spec, mode, device)
        if current["targets"] != target_hash:
            raise ValueError("Training targets changed")
        print("verified", run, flush=True)
        return
    model = build(spec, cfg, device)
    initial = s.ct.fingerprint(model.parameters())
    constant = frozen(model)
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = [v for v in model.parameters() if v.requires_grad]
    live = [v.detach() for v in params]
    shadow = [v for v, w in zip(avg.parameters(), model.parameters()) if w.requires_grad]
    decoder = [v for v in model.backbone.parameters() if v.requires_grad]
    grid = [v for v in model.project.parameters() if v.requires_grad]
    if list(map(id, params)) != list(map(id, decoder+grid)):
        raise ValueError("Expected decoder and projection parameters only")
    opt = torch.optim.AdamW([dict(params=decoder, lr=cfg["lr"]), dict(params=grid, lr=cfg["head_lr"])],
                            weight_decay=cfg["decay"], fused=True)
    rng = torch.Generator(device="cpu")
    a, b = [first.draw(cfg, rng, step, images, targets, device) for step in (1, 2)]
    with torch.no_grad():
        x, field = a[0], a[3]
        torch.testing.assert_close(model(x, field), model.base(x, field), rtol=0, atol=0)
    engine = graph_step.Gradients(spatial.objective, model, readers, a, cfg["objective"], device, b)
    checks = [engine.validate(batch) for batch in (a, b)]
    speed = engine.profile(b)
    if any(v["tensors"] != len(params) for v in checks):
        raise ValueError("An intended gradient is missing")
    print(run, initial[:12], speed, checks, s.gpu_memory(device), flush=True)
    s.capture.atomic_json(dest/"engine.json", dict(protocol=s.json_hash(cfg), checks=checks,
                          milliseconds=speed, initialized_identically=True, draws=s.ct.fingerprint([*a, *b])))
    rows, totals, started = [], torch.zeros(7, device=device), time.monotonic()
    for step, batch in enumerate(isolate.batches(cfg, images, targets, device, steps=STEPS), 1):
        if step <= 2:
            torch.testing.assert_close(batch, (a, b)[step-1], atol=0, rtol=0)
        phase = min(1., step/100)*(.2+.4*(1+math.cos(math.pi*step/STEPS)))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = cfg["lr"]*phase, cfg["head_lr"]*phase
        values = engine.backward(batch)
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, live, 1-cfg["ema"])
            totals[:6].add_(values)
            totals[6].add_(norm)
        if step % 100 == 0:
            metrics = (totals/100).tolist()
            if not all(math.isfinite(v) for v in metrics) or not 0 < metrics[0] < 30:
                raise ValueError("Unstable spatial objective")
            rows.append(dict(step=step, loss=metrics[0], pixel=metrics[1], epsilon=metrics[2],
                             responses=metrics[3], region=metrics[4], spatial=metrics[5],
                             preclip=metrics[6], lr=cfg["lr"]*phase, head_lr=cfg["head_lr"]*phase))
            totals.zero_()
        if step % 500 == 0:
            s.write_rows(dest/"trace.csv", rows)
            print(run, step, round(metrics[0], 5), round(time.monotonic()-started, 1),
                  s.gpu_memory(device), flush=True)
    if frozen(avg) != constant or frozen(model) != constant:
        raise ValueError("A frozen weight changed")
    path, key = file(cfg)
    if not s.valid(path, key):
        s.save(path, dict(step=STEPS, model=avg.state_dict()), key)
    saved = s.load(path, key)
    torch.testing.assert_close({k: v.cpu() for k, v in avg.state_dict().items()}, saved["model"], atol=0, rtol=0)
    record = dict(protocol=s.json_hash(cfg), step=STEPS, parameters=s.ct.fingerprint(avg.parameters()),
                  sha256=s.sha(path), initial=initial, frozen=constant, targets=target_hash,
                  trained=sum(p.numel() for p in params), added=sum(p.numel() for p in grid),
                  engine=s.sha(dest/"engine.json"), trace=s.sha(dest/"trace.csv"))
    s.paths.write_once(dest/"complete.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("modes", nargs="+", choices=spatial.MODES)
    args = p.parse_args()
    settings = s.setup(args.device)
    torch.cuda.set_per_process_memory_fraction(.34, args.device)
    metadata = first.data.metadata("train")
    aligned = train_signal.training(settings, metadata, args.device)
    for mode in args.modes:
        train(settings, config(metadata, mode, aligned[-1]), aligned, args.device)
        gc.collect()
        torch.cuda.empty_cache()
