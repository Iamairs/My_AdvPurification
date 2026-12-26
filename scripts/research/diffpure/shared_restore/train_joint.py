"""Fine-tune a single diffusion backbone for image and semantic recovery on the SOC train split."""
import argparse
import copy
import math
import time

import torch
from torch.nn import functional as F

import study as s
import local_observations as data
import graph_step
from advpur.research.diffpure.shared_restore import joint, local

ROOT = s.ROOT/"joint"
DEST = s.DOC/"joint"
SEED = 2611
BATCH, REGULARIZE, STEPS = 8, 2, 6000
EVAL = (1000, 3000, STEPS)
SAVE = 500
RECIPES = ("restore", "aux", "feedback", "feature")
VIEWS = {"mixed": ("clean", "pgd", "old", "color0"), "color": ("clean", "color0", "color1", "color2")}


def name(mode, recipe="mixed", seed=SEED):
    return f"{recipe}_{mode}_{seed}"


def config(meta, mode, recipe, seed):
    if mode not in RECIPES or meta["split"] != "train":
        raise ValueError("Wrong training scheme")
    result = dict(observations=s.json_hash(meta), parent=meta["control"]["model"]["ema"], seed=seed,
                train=meta["ids"], steps=STEPS, batch=BATCH, regularize=REGULARIZE,
                teacher=meta["control"]["model"]["classifier"], condition=mode in ("feedback", "feature"),
                recipe=recipe, views=list(VIEWS[recipe]), mode=mode, times=[16, 100, 180],
                lr=3e-5, head_lr=3e-4, weight_decay=.0001, grad_norm=1., ema=.997,
                amp="bf16", optimizer="AdamW_fused", supervised_classes=False,
                objective=dict(pixel=1., epsilon=.5, vector=0. if mode == "restore" else .25,
                               perceptual=.15 if mode == "feature" else 0.),
                code=s.signatures(__file__, joint.__file__, local.__file__, s.diffusion.__file__,
                                  s.diffusion.guided_package()[0].__file__))
    # One earlier run started before CUDA Graph support. Its complete protocol
    # hash, parameters and frozen dependencies must all match to use its snapshots.
    registered = DEST/name(mode, recipe, seed)/"protocol.json"
    if registered.exists():
        legacy = s.read(registered)
        if s.json_hash(legacy) == "6821f13934e6724d41b4348147473f7a7cd18d56b175b04f2a63c082188a77cc":
            result["code"]["train_joint"] = legacy["code"]["train_joint"]
            if result != legacy:
                raise ValueError("Pinned eager dependencies changed")
            return legacy
    result["code"]["graph_step"] = s.sha(graph_step.__file__)
    result["engine"] = "validate_exact_cuda_graph"
    return result


def arrays(spec, meta):
    ids, values = [], torch.empty(6, 2334, 1, 128, 128)
    for j in range(0, 2334, s.BS):
        row = data.batch(meta, j)
        ids.extend(row["ids"])
        for i, key in enumerate(data.ROUTES["train"]):
            values[i, j:j+s.BS] = row["samples"][key]["x"]
    archive = s.dual.fetch(spec, "train", "clean")
    if len(set(ids)) != 2334 or ids != archive["ids"] or s.json_hash(ids) != meta["ids"]:
        raise ValueError("Feature alignment error")
    teacher = archive["deep"][:, 0]
    if teacher.shape != (2334, 512) or not torch.isfinite(teacher).all():
        raise ValueError("Incorrect feature target")
    return values, teacher


def build(spec, info, target, device):
    torch.manual_seed(info["seed"])
    prior, known = s.prior(spec, device)
    if known["ema"] != info["parent"]:
        raise ValueError("Different initial weights")
    center = target.mean(0)
    scale = (target-center).square().mean().sqrt()
    model = joint.JointDenoiser(prior.model, prior.process, center, scale,
                                feedback=info["condition"]).to(device).requires_grad_(True)
    if (model.low, model.actual, model.high) != tuple(info["times"]):
        raise ValueError("Unexpected observation times")
    return model


def draw(info, rng, step, values, target, device):
    # Per-step randomness makes restart deterministic even at a checkpoint boundary.
    rng.manual_seed(info["seed"]*100000+step)
    n = BATCH+REGULARIZE
    k = torch.randint(len(target), (n,), generator=rng)
    source = torch.tensor([data.ROUTES["train"].index(v) for v in info["views"]]).repeat_interleave(BATCH//4)
    x = values[source, k[:BATCH]].to(device)
    clean = values[0, k].to(device)
    v = target[k[:BATCH]].to(device)
    high = torch.randn(x.shape, generator=rng).to(device)
    time = torch.randint(0, 1000, (REGULARIZE,), generator=rng).to(device)
    eps = torch.randn(clean[BATCH:].shape, generator=rng).to(device)
    return x, clean, v, high, time, eps


def objective(model, teacher, pack, weights, amp):
    x, clean, target, noise, t, eps = pack
    n = len(x)
    a = model.alpha[t, None, None, None]
    state = a.sqrt()*(2*clean[n:]-1)+(1-a).sqrt()*eps
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        reference = model.observe(x, noise) if weights["vector"] else None
        image, low = model.estimate(x, reference)
        auxiliary = model.backbone(state, t)[:, :1].float()
    pixel = local.paired_error(image, clean[:n])
    epsilon = F.mse_loss(auxiliary, eps)
    vector, perceptual = (x.new_zeros(()) for _ in range(2))
    if reference is not None:
        vector = (F.mse_loss(reference, target)+F.mse_loss(low, target))*.5/model.scale.square()
    if weights["perceptual"]:
        # The frozen feature teacher is used only while fitting this ablation.
        feature = s.tr.responses(teacher, image)[1]
        perceptual = joint.angular_error(feature, target)
    terms = dict(pixel=pixel, epsilon=epsilon, vector=vector, perceptual=perceptual)
    loss = sum(weights[k]*v for k, v in terms.items())
    return loss, torch.stack([loss.detach(), *(v.detach() for v in terms.values())])


def checkpoint(base, info, step, final=False):
    key = [s.json_hash(info), "ema" if final else "restart", step]
    filename = f"ema_{step}.pt" if final else f"slot_{(step//SAVE)%2}.pt"
    return ROOT/base/filename, key


def start_step(base, info):
    for step in range(STEPS, 0, -SAVE):
        path, key = checkpoint(base, info, step)
        if path.exists() and path.with_suffix(".json").exists() and s.read(path.with_suffix(".json"))["identity"] == key:
            if not s.valid(path, key):
                raise ValueError("Bad joint checkpoint")
            return step
    return 0


def load_net(spec, base, device, step=STEPS):
    info = s.read(DEST/base/"protocol.json")
    if info != config(data.metadata("train"), info["mode"], info["recipe"], info["seed"]):
        raise ValueError("Different joint network protocol")
    archive = s.dual.fetch(spec, "train", "clean")
    if s.json_hash(archive["ids"]) != info["train"]:
        raise ValueError("Different teacher samples")
    module = build(spec, info, archive["deep"][:, 0], device)
    path, key = checkpoint(base, info, step, True)
    record = s.read(DEST/base/f"ema_{step}.json")
    state = s.load(path, key)
    module.load_state_dict(state["model"], strict=True)
    identity = s.ct.fingerprint(module.parameters())
    if (record["sha256"] != s.sha(path) or identity != record["parameters"] or state["step"] != step
            or record["protocol"] != s.json_hash(info)):
        raise ValueError("Mismatched joint weights")
    return module.eval().requires_grad_(False), record


def train(spec, meta, info, pack, device):
    base = name(info["mode"], info["recipe"], info["seed"])
    dest = DEST/base
    s.paths.write_once(dest/"protocol.json", info)
    values, target = pack
    model = build(spec, info, target, device)
    initial = s.ct.fingerprint(model.parameters())
    if meta["control"]["model"]["classifier"] != spec["classifier"]["sha256"]:
        raise ValueError("Wrong teacher")
    mentor = s.paths.classifier(spec, device).eval().requires_grad_(False) if info["objective"]["perceptual"] else None
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    p = tuple(model.parameters())
    detached, avg = [v.detach() for v in p], list(ema.parameters())
    opt = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=info["lr"]),
                             dict(params=list(model.semantic.parameters())+list(model.condition.parameters()),
                                  lr=info["head_lr"])], weight_decay=info["weight_decay"], fused=True)
    rng = torch.Generator(device="cpu")
    begin = start_step(base, info)
    trace = []
    if begin:
        state = s.load(*checkpoint(base, info, begin))
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        trace = state["trace"]
        del state
        if not trace or trace[-1]["step"] != begin:
            raise ValueError("Broken restart")
    print(base, "start", begin, "params", sum(v.numel() for v in p), flush=True)
    model.train()
    engine = None
    if info.get("engine") == "validate_exact_cuda_graph" and begin < STEPS:
        warm = draw(info, rng, 1, values, target, device)
        check = draw(info, rng, 2, values, target, device)
        try:
            engine = graph_step.Gradients(objective, model, mentor, warm, info["objective"], device, check)
            first = engine.validate(warm)
            second = engine.validate(check)
            elapsed = engine.profile(check)
            print(base, "exact gradients", first, second, "graph ms", elapsed, flush=True)
            s.capture.atomic_json(dest/f"engine_{begin}.json", dict(graph=True, first=first, second=second,
                                  milliseconds=elapsed, protocol=s.json_hash(info)))
        except (RuntimeError, ValueError, AssertionError) as error:
            engine = None
            model.zero_grad(set_to_none=True)
            print(base, "fall back to eager", str(error)[:400], flush=True)
            s.capture.atomic_json(dest/f"engine_{begin}.json", dict(graph=False, error=str(error)[:500],
                                  protocol=s.json_hash(info)))
        torch.cuda.empty_cache()
    started, totals = time.monotonic(), torch.zeros(6, device=device)
    for step in range(begin+1, STEPS+1):
        batch = draw(info, rng, step, values, target, device)
        phase = min(1., step/200)*(.2+.4*(1+math.cos(math.pi*step/STEPS)))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = info["lr"]*phase, info["head_lr"]*phase
        if engine is None:
            opt.zero_grad(set_to_none=True)
            loss, stats = objective(model, mentor, batch, info["objective"], amp=True)
            loss.backward()
        else:
            stats = engine.backward(batch)
        norm = torch.nn.utils.clip_grad_norm_(p, info["grad_norm"])
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, detached, 1-info["ema"])
            totals[:5].add_(stats)
            totals[5].add_(norm)
        if step % 100 == 0:
            metrics = (totals/100).tolist()
            if not all(math.isfinite(v) for v in metrics) or not 0 < metrics[0] < 30:
                raise ValueError(f"Unstable loss {metrics}")
            trace.append(dict(step=step, loss=metrics[0], pixel=metrics[1], epsilon=metrics[2],
                              vector=metrics[3], perceptual=metrics[4], preclip=metrics[5],
                              lr=opt.param_groups[0]["lr"]))
            totals.zero_()
            if step == 100 or step % SAVE == 0:
                print(base, step, *(round(v, 5) for v in metrics[:5]), round(time.monotonic()-started, 1),
                      s.gpu_memory(device), flush=True)
        if step in EVAL:
            path, key = checkpoint(base, info, step, True)
            if not s.valid(path, key):
                s.save(path, dict(step=step, model=ema.state_dict()), key)
            fingerprint = s.ct.fingerprint(ema.parameters())
            s.paths.write_once(dest/f"ema_{step}.json", dict(protocol=s.json_hash(info), step=step,
                             parameters=fingerprint, sha256=s.sha(path), initial=initial, count=sum(v.numel() for v in p)))
        if step % SAVE == 0:
            path, key = checkpoint(base, info, step)
            s.save(path, dict(step=step, model=model.state_dict(), ema=ema.state_dict(),
                              opt=opt.state_dict(), trace=trace), key)
            s.write_rows(dest/"trace.csv", trace)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), steps=STEPS, trace=s.json_hash(trace),
                                                  target=s.ct.fingerprint([target]), updates=STEPS*BATCH))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("--modes", nargs="+", choices=RECIPES, default=RECIPES)
    p.add_argument("--recipe", choices=VIEWS, default="mixed")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    settings = s.setup(args.device)
    samples = data.metadata("train")
    aligned = arrays(settings, samples)
    for scheme in args.modes:
        protocol = config(samples, scheme, args.recipe, args.seed)
        train(settings, samples, protocol, aligned, args.device)
