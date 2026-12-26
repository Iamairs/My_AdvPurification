"""Controlled continued training of the periodic low-time estimator on paired placements."""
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
from advpur.research.diffpure.shared_restore import paired_position as paired


ROOT, DEST = s.ROOT/"paired_position", s.DOC/"paired_position"
PLAN = s.DOC.parent/"成对平移一致性方案.md"
CONTROL, STEPS, SEED = "equivariant", 3000, 2631
METRICS = ("loss", "pixel", "epsilon", "vector", "response", "region", "pair_image", "pair_vector",
           "edit_rms", "preclip")


def name(mode):
    paired.settings(mode)
    return f"paired_{mode}_{SEED}"


def config(meta, mode, old):
    base = baseline.config(meta, CONTROL, old)
    previous = s.read(baseline.DEST/baseline.name(CONTROL)/"complete.json")
    if (previous["protocol"] != s.json_hash(base) or base["views"] != ["clean", "pgd", "old", "color0"]
            or base["batch"] != 8 or base["regularize"] != 2):
        raise ValueError("Unexpected base training or views")
    objective = dict(base["objective"], paired=paired.settings(mode))
    code = dict(base["code"], **s.signatures(__file__, paired.__file__))
    return dict(base, strategy="paired", mode=mode, seed=SEED, steps=STEPS, lr=1.2e-5, head_lr=4.e-5,
                ema=.995, shift_seed=paired.SHIFT_SEED, objective=objective, initial=previous["parameters"],
                control=previous["protocol"], plan=s.sha(PLAN), code=code)


def file(cfg):
    return ROOT/name(cfg["mode"])/"ema.pt", [s.json_hash(cfg), STEPS, "ema"]


def load_net(spec, mode, device):
    dest = DEST/name(mode)
    cfg, done, graph = [s.read(dest/(k+".json")) for k in ("protocol", "complete", "engine")]
    old = s.read(s.paths.PAIRS/"manifest.json")["recipe"]["attack_classifier"]["sha256"]
    if (cfg != config(baseline.first.data.metadata("train"), mode, old)
            or graph["protocol"] != done["protocol"] or done["protocol"] != s.json_hash(cfg)
            or len(graph["checks"]) != 2 or any(q["max_abs"] for q in graph["checks"])):
        raise ValueError("Different paired training configuration")
    model, base = baseline.load_net(spec, CONTROL, device)
    path, key = file(cfg)
    ema = s.load(path, key)
    model.load_state_dict(ema["model"], strict=True)
    if (done["targets"] != base["targets"] or done["initial"] != base["parameters"]
            or done["shifts"] != s.ct.fingerprint([paired.shifts(mode, STEPS)])
            or done["sha256"] != s.sha(path) or done["step"] != STEPS or ema["step"] != STEPS
            or s.sha(dest/"trace.csv") != done["trace"] or s.sha(dest/"engine.json") != done["engine"]
            or done["parameters"] != s.ct.fingerprint(model.parameters())):
        raise ValueError("Changed paired checkpoint")
    return model.eval().requires_grad_(False), done


def train(spec, mode, data, meta, device):
    images, targets, readers, old = data
    cfg = config(meta, mode, old)
    folder = DEST/name(mode)
    s.paths.write_once(folder/"protocol.json", cfg)
    if (folder/"complete.json").exists():
        load_net(spec, mode, device)
        print("verified", name(mode), flush=True)
        return
    model, base = baseline.load_net(spec, CONTROL, device)
    model.train().requires_grad_(True)
    schedule = paired.shifts(mode, STEPS).to(device)
    if (s.ct.fingerprint([targets]) != base["targets"] or cfg["initial"] != base["parameters"]
            or spec["classifier"]["sha256"] != cfg["teacher"]):
        raise ValueError("Changed teachers or initial weights")
    torch.manual_seed(cfg["seed"])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = tuple(model.parameters())
    shadow, live = list(ema.parameters()), [p.detach() for p in params]
    optimizer = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=cfg["lr"]),
        dict(params=list(model.semantic.parameters())+list(model.condition.parameters()), lr=cfg["head_lr"])],
        weight_decay=cfg["weight_decay"], fused=True)
    rng = torch.Generator(device="cpu")
    def sample(i):
        v = baseline.first.draw(cfg, rng, i, images, targets, device)
        samples = paired.duplicate(v)
        for t in samples[:4]:
            torch.testing.assert_close(t[:8:2], t[1:8:2], rtol=0, atol=0)
        return (*v, schedule[i-1])
    a, b = sample(1), sample(2)
    engine = graph_step.Gradients(paired.objective, model, readers, a, cfg["objective"], device, b)
    checks = [engine.validate(k) for k in (a, b)]
    speed = engine.profile(b)
    print(mode, cfg["initial"][:12], speed, checks, flush=True)
    s.capture.atomic_json(folder/"engine.json", dict(protocol=s.json_hash(cfg), checks=checks,
        milliseconds=speed, draws=s.ct.fingerprint([*a[:-1], *b[:-1]])))
    totals = torch.zeros(len(METRICS), device=device)
    rows, start = [], time.monotonic()
    for step, batch in enumerate(isolate.batches(cfg, images, targets, device, steps=STEPS), 1):
        inputs = (*batch, schedule[step-1])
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
            metrics = (totals/100).tolist()
            if not all(math.isfinite(u) for u in metrics) or not 0 < metrics[0] < 100:
                raise ValueError("Invalid training loss")
            rows.append(dict(step=step, **dict(zip(METRICS, metrics)), lr=phase*cfg["lr"]))
            totals.zero_()
        if step % 500 == 0:
            s.write_rows(folder/"trace.csv", rows)
            print(name(mode), step, round(metrics[0], 5), round(time.monotonic()-start, 1),
                  s.gpu_memory(device), flush=True)
    path, key = file(cfg)
    if not s.valid(path, key):
        s.save(path, dict(step=STEPS, model=ema.state_dict()), key)
    stored = s.load(path, key)
    torch.testing.assert_close({k: v.cpu() for k, v in ema.state_dict().items()}, stored["model"], atol=0, rtol=0)
    done = dict(protocol=s.json_hash(cfg), step=STEPS, parameters=s.ct.fingerprint(shadow),
        sha256=s.sha(path), initial=cfg["initial"], targets=base["targets"], shifts=s.ct.fingerprint([schedule]),
        trace=s.sha(folder/"trace.csv"), engine=s.sha(folder/"engine.json"))
    s.paths.write_once(folder/"complete.json", done)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("modes", nargs="+", choices=paired.MODES)
    args = p.parse_args()
    settings = s.setup(args.device)
    torch.cuda.set_per_process_memory_fraction(.34, args.device)
    meta = baseline.first.data.metadata("train")
    aligned = train_signal.training(settings, meta, args.device)
    for mode in args.modes:
        train(settings, mode, aligned, meta, args.device)
        gc.collect()
        torch.cuda.empty_cache()
