"""One-stage comparisons from the original noise model or matched random initialization."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import math
import time

import torch

import study as s
import train_joint as first
import train_signal
import graph_step
from advpur.research.diffpure.shared_restore import attribution, fidelity

DEST = s.DOC/"isolate"
ROOT = s.ROOT/"isolate"
MODES = ("image", "read", "low", "both", "early", "scratch", "plain", "noscore", "color")
SEED = first.SEED
STEPS = first.STEPS


def name(mode):
    if mode not in MODES:
        raise ValueError("Unregistered comparison")
    return f"iso_{mode}_{SEED}"


def config(meta, mode, old):
    obj = attribution.settings(mode)
    ref = first.config(meta, "feedback", obj["recipe"], SEED)
    code = s.signatures(__file__, attribution.__file__, first.__file__, train_signal.__file__,
                        fidelity.__file__, fidelity.signal.__file__, first.joint.__file__,
                        first.local.__file__, graph_step.__file__, s.diffusion.__file__,
                        s.diffusion.guided_package()[0].__file__)
    return dict(ref, mode=mode, parent=ref["parent"] if obj["pretrained"] else None,
                objective=obj, old=old, condition=obj["source"] != "none", code=code,
                distillation=True, labels=False)


def build(spec, cfg, target, device):
    if cfg["objective"]["pretrained"]:
        model = first.build(spec, cfg, target, device)
    else:
        torch.manual_seed(cfg["seed"])
        definition = s.read(s.PRIOR/"capacity.json")["model"]
        net, process = s.diffusion.build_diffusion(definition, device)
        center = target.mean(0)
        scale = (target-center).square().mean().sqrt()
        model = first.joint.JointDenoiser(net, process, center, scale, feedback=cfg["condition"]).to(device)
    return model


def file(cfg):
    return ROOT/name(cfg["mode"])/"ema.pt", [s.json_hash(cfg), STEPS, "ema"]


def load_net(spec, run, device):
    cfg = s.read(DEST/run/"protocol.json")
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]["sha256"]
    if cfg != config(first.data.metadata("train"), cfg["mode"], old) or name(cfg["mode"]) != run:
        raise ValueError("Incompatible isolation metadata")
    record = s.read(DEST/run/"complete.json")
    target = s.dual.fetch(spec, "train", "clean")["deep"][:, 0]
    net = build(spec, cfg, target, device)
    if s.ct.fingerprint(net.parameters()) != record["initial"]:
        raise ValueError("Initialization changed")
    path, key = file(cfg)
    ema = s.load(path, key)
    net.load_state_dict(ema["model"], strict=True)
    if (s.ct.fingerprint(net.parameters()) != record["parameters"] or s.sha(path) != record["sha256"]
            or s.json_hash(cfg) != record["protocol"] or record["step"] != STEPS or ema["step"] != STEPS
            or s.sha(DEST/run/"trace.csv") != record["trace"]):
        raise ValueError("Corrupt isolation archive")
    return net.requires_grad_(False).eval(), record


def batches(cfg, images, targets, device, steps=STEPS):
    """Reuse the original CPU generator and draw order, overlap data generation with the previous step."""
    rng = torch.Generator(device="cpu")
    def host(step):
        return tuple(v.pin_memory() for v in first.draw(cfg, rng, step, images, targets, "cpu"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(host, 1)
        for step in range(1, steps+1):
            data = future.result()
            if step < steps:
                future = pool.submit(host, step+1)
            yield tuple(v.to(device, non_blocking=True) for v in data)


def train(spec, cfg, inputs, device):
    run = name(cfg["mode"])
    dest = DEST/run
    s.paths.write_once(dest/"protocol.json", cfg)
    images, targets, readers, other = inputs
    if cfg["old"] != other or cfg["teacher"] != spec["classifier"]["sha256"]:
        raise ValueError("Changed supervision")
    target_hash = s.ct.fingerprint([targets])
    if (dest/"complete.json").exists():
        _, current = load_net(spec, run, device)
        if current["targets"] != target_hash:
            raise ValueError("Training data changed")
        return
    model = build(spec, cfg, targets[:, :512].contiguous(), device).requires_grad_(True).train()
    initial = s.ct.fingerprint(model.parameters())
    initial_heads = s.ct.fingerprint([*model.semantic.parameters(), *model.condition.parameters()])
    if cfg["objective"]["pretrained"] and initial != s.read(first.DEST/"mixed_feature_2611/ema_6000.json")["initial"]:
        raise ValueError("Unexpected pretrained initialization")
    avg = copy.deepcopy(model).eval().requires_grad_(False)
    params = tuple(model.parameters())
    shadow, live = list(avg.parameters()), [p.detach() for p in params]
    optimizer = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=cfg["lr"]),
        dict(params=list(model.semantic.parameters())+list(model.condition.parameters()), lr=cfg["head_lr"])],
        weight_decay=cfg["weight_decay"], fused=True)
    rng = torch.Generator(device="cpu")
    def draw(step):
        return first.draw(cfg, rng, step, images, targets, device)
    a, b = draw(1), draw(2)
    engine = graph_step.Gradients(attribution.objective, model, readers, a, cfg["objective"], device, b)
    checks = [engine.validate(t) for t in (a, b)]
    speed = engine.profile(b)
    print(run, initial[:12], speed, checks, flush=True)
    s.capture.atomic_json(dest/"engine.json", dict(protocol=s.json_hash(cfg), checks=checks, milliseconds=speed))
    totals = torch.zeros(7, device=device)
    rows, start = [], time.monotonic()
    for step, batch in enumerate(batches(cfg, images, targets, device), 1):
        if step in (1, 2):
            torch.testing.assert_close(batch, (a, b)[step-1], atol=0, rtol=0)
        phase = min(1., step/200)*(.2+.4*(1+math.cos(math.pi*step/STEPS)))
        optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = cfg["lr"]*phase, cfg["head_lr"]*phase
        stats = engine.backward(batch)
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
                trace=s.sha(dest/"trace.csv"), initial_heads=initial_heads)
    s.paths.write_once(dest/"complete.json", done)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("modes", nargs="+", choices=MODES)
    args = p.parse_args()
    settings = s.setup(args.device)
    torch.cuda.set_per_process_memory_fraction(.34, args.device)
    meta = first.data.metadata("train")
    aligned = train_signal.training(settings, meta, args.device)
    for mode in args.modes:
        train(settings, config(meta, mode, aligned[-1]), aligned, args.device)
        gc.collect()
        torch.cuda.empty_cache()
