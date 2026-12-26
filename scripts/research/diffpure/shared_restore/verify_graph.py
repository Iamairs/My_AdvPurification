"""Audit matched data, gradients, clipping, AdamW state and EMA over real training steps.

This is a numerical check on train data, not a new experiment or a saved network.
"""
import argparse
import copy
import gc
import math

import torch

import study as s
import train_joint as train
from graph_step import Gradients


def run(spec, info, data, device, use_graph, steps):
    values, target = data
    model = train.build(spec, info, target, device).train()
    mentor = (s.paths.classifier(spec, device).eval().requires_grad_(False)
              if info["objective"]["perceptual"] else None)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = tuple(model.parameters())
    shadow = list(ema.parameters())
    detached = [p.detach() for p in params]
    opt = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=info["lr"]),
                             dict(params=list(model.semantic.parameters())+list(model.condition.parameters()),
                                  lr=info["head_lr"])], weight_decay=info["weight_decay"], fused=True)
    rng = torch.Generator(device="cpu")

    def draw(step):
        return train.draw(info, rng, step, values, target, device)

    if use_graph:
        engine = Gradients(train.objective, model, mentor, draw(1), info["objective"], device, draw(2))
        for step in (1, 2):
            engine.validate(draw(step))
        engine.profile(draw(2), repeats=3)
    records = []
    for step in range(1, steps+1):
        inputs = draw(step)
        phase = min(1., step/200)*(.2+.4*(1+math.cos(math.pi*step/train.STEPS)))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = info["lr"]*phase, info["head_lr"]*phase
        if use_graph:
            stats = engine.backward(inputs)
        else:
            opt.zero_grad(set_to_none=True)
            loss, stats = train.objective(model, mentor, inputs, info["objective"], amp=True)
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, info["grad_norm"])
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, detached, 1-info["ema"])
        records.append(dict(step=step, stats=stats.tolist(), norm=float(norm)))
    moments = [v for p in params if p in opt.state for v in opt.state[p].values()]
    return dict(records=records, final=s.ct.fingerprint(params), ema=s.ct.fingerprint(shadow),
                optimizer=s.ct.fingerprint(moments), active=len(opt.state))


def audit(device, modes, steps):
    spec = s.setup(device)
    # The independent audit holds CPU fingerprints and an extra teacher in the feature arm.
    torch.cuda.set_per_process_memory_fraction(.32, device)
    meta = train.data.metadata("train")
    data = train.arrays(spec, meta)
    result = {}
    for mode in modes:
        info = train.config(meta, mode, "mixed", train.SEED)
        outcomes = []
        for replay in (False, True):
            gc.collect()
            torch.cuda.empty_cache()
            outcomes.append(run(spec, info, data, device, replay, steps))
        if outcomes[0] != outcomes[1]:
            raise AssertionError(f"Update mismatch in {mode}: {outcomes!r}")
        result[mode] = dict(matched=True, protocol=s.json_hash(info), **outcomes[0])
        print(mode, "equal", steps, "updates", outcomes[0]["final"][:12], flush=True)
    record = dict(steps=steps, modes=result, torch=str(torch.__version__), code=s.signatures(
        __file__, train.__file__, train.graph_step.__file__))
    s.paths.write_once(train.DEST/f"verified_{steps}_{'_'.join(modes)}.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--modes", nargs="+", choices=train.RECIPES, default=train.RECIPES)
    args = p.parse_args()
    if args.steps < 3:
        p.error("Check at least three updates, including an unseen batch")
    audit(args.device, args.modes, args.steps)
