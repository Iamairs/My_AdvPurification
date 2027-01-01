"""Post-hoc, no refit. Two-factor intervention at fixed learned gates and matched displacement."""

import time

import numpy as np
import torch

from ....common.artifacts import file_hash, json_hash
from ..reference_mechanism.image_measures import measures
from . import cohort, compare, model, objectives, protocol as p, readers, report, train
from .statistics import intervals

DOC = p.DOC / "intervention"


def variants(pair, gates):
    """Switch one component back to S. The uniform control uses no original image."""
    a, u = gates.chunk(2, 1)
    ones = torch.ones_like(a)
    q = model.fuse(pair, gates)
    delta = (q - pair.strong).flatten(1).norm(dim=1)
    extent = (pair.light - pair.strong).flatten(1).norm(dim=1)
    raw = delta / extent.clamp_min(1e-12)
    matched = torch.lerp(pair.strong, pair.light, raw.clamp(0, 1)[:, None, None, None])
    return dict(S=pair.strong, Q=q, amplitude=model.fuse(pair, torch.cat((a, ones), 1)),
                layout=model.fuse(pair, torch.cat((ones, u), 1)), uniform=matched), raw


def contributions(s, amplitude, layout, q):
    """Two orders of intervention. Attribute half of the interaction to each component."""
    a = ((amplitude - s) + (q - layout)) * 0.5
    u = ((layout - s) + (q - amplitude)) * 0.5
    return a, u


def stamp(lock, route, seed):
    return dict(cohort=json_hash(lock), route=route, seed=seed, code=file_hash(__file__),
                torch=str(torch.__version__))


def one_batch(a, x, y, z, reader, pur, net, rng):
    pair = model.generate(pur, a, z)
    w = net.weights(pair.features)
    views, raw = variants(pair, w)
    c, eligible = objectives.controls(views["S"], views["Q"], rng)
    magnitude = (views["Q"] - views["S"]).abs()
    for j, draw in enumerate(c):
        torch.testing.assert_close((draw - views["S"]).abs(), magnitude, rtol=0, atol=1.2e-7)
        views[f"random{j}"] = draw
    stats = {}
    for key, image in views.items():
        logits = reader(image)
        metrics = measures(image, x)
        displacement = (image - views["S"]).flatten(1).square().mean(1).sqrt() * 255
        stats[key] = dict(pred=logits.argmax(1), margin=objectives.margin(logits, y),
                          rmse=metrics["rmse"], ssim=metrics["ssim"], displacement=displacement)
    return dict(stats=stats, raw=raw, eligible=eligible), pair, views, w


@torch.no_grad()
def run(cfg, plan, root, device):
    lock = p.read(cohort.DOC / "lock.json")
    chips, fields, ar, meta = cohort.cohort(cfg, plan)
    pur = p.diffusion(cfg, device)
    nets = readers.readers(cfg, device)
    entry = lock["learned"]["Q"]
    net, _ = train.load(root, entry["name"], device, sha=entry["sha256"])
    seed = plan["sign_seed"] + 5000
    for idx, route in enumerate(meta["routes"][1:], 1):
        path = root / "intervention" / f"{idx:02d}.pt"
        identity = stamp(lock, route, seed)
        if path.with_suffix(".json").exists():
            p.cp.cached(path, identity)
            continue
        start = time.monotonic()
        primary = compare.load_results(root, "main", idx, lock)
        src = route.split("/")[0]
        reader = nets[src]
        col = cohort.READERS.index(src)
        batch = meta["batch"]
        inputs = compare.verified_input(chips, ar, meta, route, nets, device, batch)
        rng = torch.Generator(device=device).manual_seed(seed)
        results, examples = [], []
        for offset in range(0, len(chips), batch):
            sl = slice(offset, offset + batch)
            a, x, y, z = [v[sl].to(device) for v in (inputs, chips.clean, chips.labels, fields)]
            record, pair, views, gates = one_batch(a, x, y, z, reader, pur, net, rng)
            results.append(record)
            if route in EXAMPLES:
                choice = EXAMPLES[route]
                hit = primary["images"]["Q"]["pred"][:, col] == chips.labels
                base = primary["images"]["S"]["pred"][:, col] == chips.labels
                keep = {"lost": base & ~hit, "gain": ~base & hit, "both": base & hit}[choice]
                which = torch.where(keep)[0]
                if len(which) and offset <= int(which[0]) < offset + len(a):
                    j = int(which[0]) - offset
                    images = torch.cat([v[j] for v in (x, a, pair.light, pair.strong, views["Q"],
                                       views["amplitude"], views["layout"])])
                    examples.append(dict(index=int(which[0]), images=images.cpu(), gates=gates[j].cpu()))
        full = compare.merge(results)
        for name in ("S", "Q"):
            replay = full["stats"][name]
            original = primary["images"][name]
            if not torch.equal(replay["pred"], original["pred"][:, col]):
                raise ValueError("Frozen input/output replay failed")
            torch.testing.assert_close(replay["rmse"], original["quality"][:, 0], rtol=0, atol=0)
        p.cp.stamped_save(path, dict(**full, examples=examples), identity)
        print(idx, route, round(time.monotonic() - start, 2), "s", flush=True)
    summarize(root, plan)


EXAMPLES = {"resnet18/autoattack_8_255": "gain", "vit_tiny_patch16/fgsm_8_255": "lost",
            "mobilenet_v1/pgd_8_255": "lost", "vgg19/pgd_8_255": "both"}


def records(root, plan):
    lock = p.read(cohort.DOC / "lock.json")
    seed = plan["sign_seed"] + 5000
    return {k: p.cp.cached(root / "intervention" / f"{i:02d}.pt", stamp(lock, k, seed))
            for i, k in enumerate(cohort.routes()[1:], 1)}


def summarize(root, plan):
    meta = p.read(cohort.DOC / "cohort.json")
    data = records(root, plan)
    labels = np.asarray(meta["labels"])
    effects, methods, cases = [], [], []
    for budget in (8, 4):
        routes = [s for s in data if s.endswith(f"_{budget}_255")]
        def stack(method, key):
            v = torch.stack([data[k]["stats"][method][key] for k in routes]).numpy()
            return (v == labels[None, :]).astype(float) if key == "pred" else v.astype(float)

        for kind, group, rows in report.grouped_indices(routes):
            header = dict(budget=budget, scope=kind, group=group, n=len(labels) * len(rows))
            for name in ("S", "Q", "amplitude", "layout", "uniform"):
                methods.append(dict(**header, method=name,
                                    correct=int(stack(name, "pred")[rows].sum()),
                                    accuracy=100 * report.mean(stack(name, "pred")[rows]),
                                    rmse=report.mean(stack(name, "rmse")[rows]),
                                    ssim=report.mean(stack(name, "ssim")[rows]),
                                    change_from_S=report.mean(stack(name, "displacement")[rows])))
            s, a, u, q, ctrl, c1, c2 = [stack(k, "pred")[rows] for k in
                                      ("S", "amplitude", "layout", "Q", "uniform", "random0", "random1")]
            lost = (s == 1) & (q == 0)
            gain = (s == 0) & (q == 1)
            rand = 0.5 * (c1 + c2)
            row = dict(**header, lost=int(lost.sum()), gain=int(gain.sum()),
                       S_to_Q_pp=100 * report.mean(q - s), Q_minus_uniform_pp=100 * report.mean(q - ctrl),
                       random_correct_pct=100 * report.mean(rand),
                       random_correct_among_lost_pct=100 * report.mean(rand[lost]) if lost.any() else "",
                       amplitude_only_correct_among_lost=int(a[lost].sum()),
                       layout_only_correct_among_lost=int(u[lost].sum()),
                       neither_single_breaks=int(((a == 1) & (u == 1) & lost).sum()),
                       both_single_break=int(((a == 0) & (u == 0) & lost).sum()),
                       fraction_clipped=report.mean(torch.stack([data[routes[i]]["raw"] for i in rows]).numpy() > 1),
                       eligible=report.mean(torch.stack([data[routes[i]]["eligible"] for i in rows]).numpy()))
            values = {}
            for key in ("pred", "rmse", "ssim"):
                arr = [stack(m, key)[rows] for m in ("S", "amplitude", "layout", "Q")]
                first, second = contributions(*arr)
                np.testing.assert_allclose(first + second, arr[-1] - arr[0], atol=1e-7)
                unit = "pp" if key == "pred" else key
                scale = 100 if key == "pred" else 1
                values[f"amplitude_{unit}"] = first * scale
                values[f"layout_{unit}"] = second * scale
            values.update(uniform_diff=(q - ctrl) * 100, random_diff=(rand - q) * 100)
            matrix = np.column_stack([v.mean(0) for v in values.values()])
            lo, hi = intervals(matrix, labels, plan["bootstrap_seed"])
            for j, key in enumerate(values):
                row.update({key: report.mean(matrix[:, j]), f"{key}_low": lo[j], f"{key}_high": hi[j]})
            effects.append(row)
        for key in routes:
            for ex in data[key]["examples"]:
                j = ex["index"]
                entry = dict(route=key, reason=EXAMPLES[key], index=j, id=meta["ids"][j], label=labels[j])
                for name, stats in data[key]["stats"].items():
                    entry.update({f"{name}_{k}": v[j].item() for k, v in stats.items()})
                cases.append(entry)
    p.save_csv(DOC / "methods.csv", methods)
    p.save_csv(DOC / "effects.csv", effects)
    if cases:
        p.save_csv(DOC / "examples.csv", cases)
