"""Run B/C/D/E on identical draws, updating only decoder kernels and the semantic projection."""
import argparse
import copy
import gc
import math
import time

import torch

import bridge_data as data
from bridge_data import DEST, ROOT, DEVICE, s, path
import graph_step
from advpur.research.diffpure.semantic_reverse import paired_model as net

SEED, DRAW, RANK, STEPS, SAVE = 27142, 27143, 4, 1500, 250
MODES = ("B", "C", "D", "E")
HALF = 4


def order():
    rng = torch.Generator().manual_seed(DRAW)
    n = STEPS*HALF
    chosen = torch.cat([torch.randperm(data.N, generator=rng) for _ in range(math.ceil(n/data.N))])[:n]
    # One permutation of 20 times per cycle, independent sign/field/reference choices.
    ticks = torch.cat([torch.randperm(data.T, generator=rng) for _ in range(n//data.T)])
    choices = torch.randint(0, 2, (3, n), generator=rng)
    return torch.stack((chosen, ticks, *choices), 0).view(5, STEPS, HALF).transpose(0, 1).contiguous()


class Cases:
    def __init__(self, spec, model_id, process):
        self.meta, self.done, self.x, self.states, self.vectors, self.noise = data.verify(spec, model_id)
        self.constant = self.vectors[0].mean((0, 1))
        self.order = order()
        self.schedule = path.Schedule(process)
        self.ab = torch.tensor([self.schedule.ab[i] for i in self.schedule.grid], dtype=torch.float32)
        self.times = torch.tensor(self.schedule.grid)
        if self.schedule.sigma != self.done["sigma"] or not torch.isfinite(self.constant).all():
            raise ValueError("Invalid training schedule or reference")

    def get(self, step, mode):
        ids, k, field, sign, r = self.order[step-1]
        clean = self.x[0, ids]
        target = torch.cat((clean, self.x[1, ids]))
        v = self.vectors[:, ids, r].flatten(0, 1)
        if mode == "B":
            v = self.constant.expand_as(v).contiguous()
        teacher = self.states[ids, field, sign, k]
        opts = {}
        if mode == "D":
            opts["gaussian"] = (self.noise[ids, field]*(1-2*sign[:, None, None, None])).repeat(2, 1, 1, 1)
        if mode == "E":
            opts["alternative"] = self.states[ids, 1-field, sign, k].repeat(2, 1, 1, 1).chunk(2, dim=1)
        a, b = self.ab[k].repeat(2, 1).T[:, :, None, None, None]
        state, eps = path.paired_targets(mode, clean.repeat(2, 1, 1, 1), target, a, b, self.schedule.sigma,
                                         teacher.repeat(2, 1, 1, 1).chunk(2, dim=1), **opts)
        return tuple(v.contiguous().to(DEVICE) for v in (state, self.times[k].repeat(2), v, eps))


def make(backbone, constant):
    torch.manual_seed(SEED)
    return net.PairedNoise(backbone, constant.cpu(), RANK).to(DEVICE).eval()


def info(meta, done, mode):
    if mode not in MODES:
        raise ValueError("Unknown group")
    return dict(stage="development-only", teacher=s.json_hash(meta), targets=s.json_hash(done), mode=mode,
                initialization=SEED, batch=HALF*2, seed=DRAW, order=s.ct.fingerprint([order()]),
                rank=RANK, step_count=STEPS, checkpoint=SAVE, optimizer="AdamW fused", lr=1e-4, weight_decay=1e-4,
                grad_clip=1., ema=.997, precision="float32", identity_pairs=True, fixed_half=True, steps=20,
                condition="train_clean_mean" if mode == "B" else "actual_query_reference",
                code=s.signatures(__file__, net.__file__, path.__file__, data.__file__, graph_step.__file__))


def objective(model, teacher, pack, weights, amp):
    # Graph replay passes the historical amp flag. This pilot always uses float32.
    state, t, v, target = pack
    predicted = model(state, t, model.condition(v))
    err = (predicted-target).square().flatten(1).mean(1)
    loss = err.mean()
    stats = (loss, err[:HALF].mean(), err[HALF:].mean(), target.square().mean())
    return loss, torch.stack([x.detach() for x in stats])


def file(cfg, step, which="restart"):
    suffix = "ema" if which == "ema" else f"restart_{(step//SAVE)%2}"
    return ROOT/"train"/cfg["mode"]/(suffix+".pt"), [s.json_hash(cfg), step, which]


def resume(cfg):
    for step in range(STEPS, 0, -SAVE):
        f, key = file(cfg, step)
        if f.exists() and f.with_suffix(".json").exists() and s.read(f.with_suffix(".json"))["identity"] == key:
            return s.load(f, key)
    return None


def load_model(backbone, cfg):
    f, key = file(cfg, STEPS, "ema")
    state = s.load(f, key)
    record = s.read(DEST/"train"/cfg["mode"]/"complete.json")
    model = make(backbone, state["constant"])
    model.adapters.load_state_dict(state["ema"], strict=True)
    if (s.sha(f) != record["sha256"] or record["protocol"] != s.json_hash(cfg)
            or s.ct.fingerprint(model.adapters.parameters()) != record["parameters"]
            or s.ct.fingerprint([model.constant]) != record["constant"] or state["step"] != STEPS):
        raise ValueError("Wrong pilot weights")
    return model.eval().requires_grad_(False), record


def train(backbone, dataset, mode, smoke=False):
    cfg = info(dataset.meta, dataset.done, mode)
    dest = DEST/"train"/mode
    if not smoke:
        s.paths.write_once(dest/"protocol.json", cfg)
        if (dest/"complete.json").exists():
            load_model(backbone, cfg)
            print("verified completed group", mode, flush=True)
            return
    model = make(backbone, dataset.constant)
    parameters = tuple(model.adapters.parameters())
    initial = s.ct.fingerprint(parameters)
    count = sum(p.numel() for p in parameters)
    if any(p.requires_grad for p in backbone.parameters()):
        raise ValueError("The base U-Net must remain frozen")
    first = dataset.get(1, mode)
    with torch.no_grad():
        state, t, v, target = first
        estimate = model(state, t, model.condition(v))
        torch.testing.assert_close(estimate, backbone(state, t)[:, :1], rtol=0, atol=0)
        if mode in ("B", "C"):
            torch.testing.assert_close(estimate[:HALF], target[:HALF], atol=2e-5, rtol=0)
    ema = copy.deepcopy(model.adapters).eval().requires_grad_(False)
    moving, current = list(ema.parameters()), [p.detach() for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    cached = resume(cfg) if not smoke else None
    begin, records = 0, []
    if cached:
        model.adapters.load_state_dict(cached["model"])
        ema.load_state_dict(cached["ema"])
        optimizer.load_state_dict(cached["optimizer"])
        begin, records = cached["step"], cached["trace"]
        if not records or records[-1]["step"] != begin:
            raise ValueError("Incomplete checkpoint")
    print("group", mode, "start", begin, "trainable", count, "init", initial[:12], flush=True)
    engine, replayed = None, False
    if begin < STEPS:
        try:
            second = dataset.get(2, mode)
            engine = graph_step.Gradients(objective, model, None, first, None, DEVICE, second)
            diffs = [engine.validate(b) for b in (first, second)]
            print("exact gradient replay", mode, diffs, flush=True)
            replayed = True
        except (RuntimeError, ValueError, AssertionError) as error:
            engine = None
            model.zero_grad(set_to_none=True)
            print("eager fallback", str(error)[:350], flush=True)
            torch.cuda.empty_cache()
    start, total = time.monotonic(), torch.zeros(5, device=DEVICE)
    interval = 5 if smoke else 50
    for step in range(begin+1, 6 if smoke else STEPS+1):
        inputs = dataset.get(step, mode)
        if engine is None:
            optimizer.zero_grad(set_to_none=True)
            loss, stats = objective(model, None, inputs, None, False)
            loss.backward()
        else:
            stats = engine.backward(inputs)
        norm = torch.nn.utils.clip_grad_norm_(parameters, cfg["grad_clip"])
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(moving, current, 1-cfg["ema"])
            total[:4].add_(stats)
            total[-1].add_(norm)
        if step % interval == 0:
            metrics = (total/interval).tolist()
            total.zero_()
            if not all(math.isfinite(z) for z in metrics) or metrics[0] <= 0 or metrics[4] <= 0:
                raise ValueError(f"Unstable loss or no learning: {metrics}")
            records.append(dict(step=step, loss=metrics[0], clean=metrics[1], pgd=metrics[2],
                                target_energy=metrics[3], preclip=metrics[4]))
            if step == interval or step % SAVE == 0:
                print(mode, step, *(round(x, 6) for x in metrics), "seconds", round(time.monotonic()-start, 1),
                      "peak MiB", s.gpu_memory(DEVICE), flush=True)
        if step % SAVE == 0:
            f, key = file(cfg, step)
            s.save(f, dict(step=step, model=model.adapters.state_dict(), ema=ema.state_dict(),
                           optimizer=optimizer.state_dict(), trace=records), key)
            s.write_rows(dest/"trace.csv", records)
    if s.ct.fingerprint(backbone.parameters()) != dataset.meta["model"]["ema"]:
        raise ValueError("Frozen backbone was changed")
    if s.ct.fingerprint(ema.parameters()) == initial:
        raise ValueError("Unchanged weights")
    if smoke:
        return
    f, key = file(cfg, STEPS, "ema")
    if not s.valid(f, key):
        s.save(f, dict(step=STEPS, constant=model.constant.cpu(), ema=ema.state_dict()), key)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(cfg), steps=STEPS, count=count, initial=initial,
                       parameters=s.ct.fingerprint(ema.parameters()), constant=s.ct.fingerprint([model.constant]),
                       sha256=s.sha(f), replayed=replayed, peak_mib=s.gpu_memory(DEVICE), trace=s.sha(dest/"trace.csv")))
    del engine, optimizer
    load_model(backbone, cfg)


def main(args):
    spec = s.setup(DEVICE)
    shared, identity = s.model(spec, DEVICE)
    dataset = Cases(spec, identity, shared.purifier.process)
    for mode in args.groups:
        train(shared.purifier.model, dataset, mode, args.smoke)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--smoke", action="store_true")
    main(p.parse_args())
