"""Full-chain validation with the project's existing randomized-defense evaluator."""
from __future__ import annotations

from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.attacks import pgd
from .....common.evaluation.arithmetic import evaluation_arithmetic
from ...reference_mechanism.image_measures import measures
from .. import resources
from . import evaluate, fit, protocol as p


def settings():
    return dict(steps=10, eot=4, restarts=1, random_start=True, epsilon=8/255, step_size=2/255,
                norm="linf", loss="ce", target="full_defense", gradient="exact_discrete")


class Draws:
    def __init__(self, net, reader, level, seed):
        self.net, self.reader, self.level = net, reader, level
        self.seed, self.cursor = seed, 0

    def image(self, x):
        rng = torch.Generator(device=x.device).manual_seed(self.seed+self.cursor)
        self.cursor += 1
        return self.net(x, torch.randn(x.shape, generator=rng, device=x.device), self.level)

    def __call__(self, x):
        return self.reader(self.image(x))


@torch.no_grad()
def independent(net, reader, level, y, clean, labels, seed, repeats=4):
    model = Draws(net, reader, level, seed)
    outputs = [model.image(y) for _ in range(repeats)]
    logits = torch.stack([reader(image) for image in outputs])
    predicted = logits.argmax(2)
    both = torch.stack([measures(im, clean)["ssim"] for im in outputs])
    return dict(mean_logits=logits.mean(0).argmax(1).tolist(),
                correct_draws=(predicted == labels).sum(0).tolist(), first=predicted[0].tolist(),
                mean_ssim=both.mean(0).tolist())


def evaluate_pair(net, reader, original, fixed, labels, level, seed):
    recipe = settings()
    torch.manual_seed(seed)
    f = Draws(net, reader, level, seed+1)
    with torch.enable_grad():
        adaptive = pgd.pgd_eot(f, original, labels, recipe)
    if f.cursor != (recipe["steps"]+1)*recipe["eot"]:
        raise ValueError("Unexpected number of independent draws")
    norm = (adaptive-original).abs().flatten(1).amax(1)
    if adaptive.min() < 0 or adaptive.max() > 1 or norm.max() > recipe["epsilon"]+2e-6:
        raise ValueError("Invalid input or perturbation budget")
    rows = []
    for name, y in (("clean", original), ("fixed", fixed), ("adaptive", adaptive)):
        metrics = independent(net, reader, level, y, original, labels, seed+100)
        for j, target in enumerate(labels.tolist()):
            rows.append(dict(offset=j, label=target, condition=name,
                             **{k: v[j] for k, v in metrics.items()},
                             linf=float((y[j]-original[j]).abs().max())))
    return rows


def run(cfg, data, device, methods, *, batches=20):
    """Matched random starts for each defense, independently scored on four new fields.

    Transient adaptive tensors are discarded, preserving all existing classifier-only inputs.
    """
    if not 1 <= batches <= 20:
        raise ValueError("Choose at most the 200 fixed test IDs")
    chips, groups, _ = evaluate.inputs(cfg, data, "test")
    fixed = groups["resnet18/pgd_8_255"]
    reader, _ = resources.frozen_reader(cfg, data, device)
    level = cfg["local_preconditioning"]["level"]
    out = p.folder(cfg)/"adaptive"
    with evaluation_arithmetic("strict_fp32") as policy:
        models = {method: fit.load(cfg, data, method, device) for method in methods}
        for method, model in models.items():
            audit = p.read_json(p.RESULTS/"gradients"/(method+".json"))
            if (audit["weights"] != p.tensor_digest(model.state_dict().values()) or not audit["exact_forward"]
                    or audit["input_gradient"] <= 0):
                raise ValueError("Missing full-chain gradient smoke")
        meta = dict(recipe=settings(), source=resources.READER, level=level, steps=20, batch=10,
                    ids=json_hash(chips.ids), fixed=p.tensor_digest([fixed]), profile="SAR_adaptive_EOT",
                    draws=4, code=file_hash(Path(__file__)), pgd=file_hash(pgd.__file__), arithmetic=policy)
        rows = []
        for i in range(batches):
            start = 10*i
            x, y, labels = [v[start:start+10].to(device) for v in (chips.clean, fixed, chips.labels)]
            for name, model in models.items():
                target = out/name/f"{i:02d}.json"
                identity = dict(**meta, model=name, weights=p.read_json(p.RESULTS/"gradients"/(name+".json"))["weights"],
                                batch_start=start, seed=181100+1000*i)
                if not target.exists():
                    t0 = monotonic()
                    torch.cuda.reset_peak_memory_stats(device)
                    batch_rows = evaluate_pair(model, reader, x, y, labels, level, identity["seed"])
                    atomic_json(target, dict(identity=identity, rows=batch_rows, seconds=round(monotonic()-t0, 3),
                                peak_mib=torch.cuda.max_memory_reserved()//2**20))
                record = p.read_json(target)
                if record["identity"] != identity or len(record["rows"]) != 30:
                    raise ValueError("Mismatched full-chain record")
                rows.extend(dict(method=name, index=start+r["offset"], **r) for r in record["rows"])
                print(name, start+10, "of", 10*batches, record["seconds"], "s", record["peak_mib"], "MiB",
                      sum(v["label"] == v["mean_logits"] for v in record["rows"] if v["condition"] == "adaptive"),
                      "/10 adaptive mean logits", flush=True)
        folder = p.RESULTS/"adaptive"
        p.save_csv(folder/"scores.csv", rows)
        summary = []
        for name in methods:
            for key in ("clean", "fixed", "adaptive"):
                subset = [r for r in rows if r["method"] == name and r["condition"] == key]
                summary.append(dict(model=name, condition=key, n=len(subset),
                                    single_draw=np.mean([r["first"] == r["label"] for r in subset]),
                                    expected_single=np.mean([r["correct_draws"]/4 for r in subset]),
                                    mean_logits=np.mean([r["mean_logits"] == r["label"] for r in subset]),
                                    ssim=np.mean([r["mean_ssim"] for r in subset])))
        p.save_csv(folder/"summary.csv", summary)
        atomic_json(folder/"protocol.json", dict(**meta, count=10*batches, seed="181100+1000*batch",
                    methods={name:p.tensor_digest(m.state_dict().values()) for name, m in models.items()}))
