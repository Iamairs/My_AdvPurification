"""Localize differences in the full-field SSIM. Masks are for scoring only."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from .....common.artifacts import atomic_json, file_hash, json_hash
from .....common.config import resolve_path
from .....common.evaluation.arithmetic import evaluation_arithmetic
from ...reference_mechanism.image_measures import measures
from .. import readout
from . import evaluate, external, fit, moments as mo, protocol as p

WINDOW = 8
METHODS = ("direct", "paired")


def ssim_map(x, y):
    """Same formula, valid 11x11 locations and radiometric units as image_measures."""
    t = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    kernel = torch.softmax(-.5*(t/1.5).square(), 0)
    data = torch.cat((x, y, x*x, y*y, x*y))
    a, b, aa, bb, ab = F.conv2d(data, torch.outer(kernel, kernel)[None, None]).chunk(5)
    v = (aa-a*a).clamp_min(0)+(bb-b*b).clamp_min(0)
    return ((2*a*b+.01**2)/(a*a+b*b+.01**2))*((2*(ab-a*b)+.03**2)/(v+.03**2))


def scale_bounds(training):
    if not all(key.startswith("train/") for key in training.ids):
        raise ValueError("Use training images for thresholds")
    scales = torch.cat([mo.stats(x, WINDOW)[1].flatten() for x in training.clean.split(32)])*255
    return scales.quantile(torch.tensor([.25, .75])).tolist()


def roi_maps(x, bounds, boxes=None):
    """Partition SSIM centers by scale and separately by annotation proximity."""
    lo, hi = bounds
    scale = mo.full(mo.stats(x, WINDOW)[1], WINDOW)[:, :, 5:-5, 5:-5]*255
    masks = dict(low=scale <= lo, middle=(scale > lo) & (scale <= hi), high=scale > hi)
    if boxes is not None:
        in_box = boxes[:, :, 5:-5, 5:-5].bool()
        near = F.max_pool2d(boxes.float(), 11, stride=1).bool()
        masks.update(in_box=in_box, near_box=near & ~in_box, outside=~near)
    return masks


def rectangles(root, metadata):
    folder = resolve_path(root)/metadata["dataset"]/"coco"/metadata["split"]/"annotations"
    path = folder/(metadata["split"]+".json")
    if file_hash(path) != metadata["manifest"]:
        raise ValueError("Unexpected test annotations")
    info = p.read_json(path)
    filenames = {entry["id"]: entry["file_name"] for entry in info["images"]}
    boxes = defaultdict(list)
    for mark in info["annotations"]:
        if not mark.get("iscrowd", False) and mark["area"] > 0:
            boxes[filenames[mark["image_id"]]].append(mark["bbox"])
    size = external.SIZE
    xy = torch.arange(size, dtype=torch.float64)+.5
    result = []
    for crop in metadata["crops"]:
        pixels = torch.zeros((size, size), dtype=torch.bool)
        for left, top, w, h in boxes[crop["tile"]]:
            x, y = xy+crop["left"]-left, xy+crop["top"]-top
            pixels |= ((y >= 0) & (y < h))[:, None] & ((x >= 0) & (x < w))[None, :]
        result.append(pixels)
    return torch.stack(result)[:, None]


def statistics(fields, masks):
    row = {}
    for key, mask in masks.items():
        row[key] = {name: (value*mask).flatten(1).mean(1).double().numpy() for name, value in fields.items()}
        row[key]["weight"] = mask.double().flatten(1).mean(1).numpy()
    for family in (("low", "middle", "high"), ("in_box", "near_box", "outside")):
        if family[0] in masks:
            np.testing.assert_allclose(sum(row[k]["weight"] for k in family), 1.)
            for name, v in fields.items():
                np.testing.assert_allclose(sum(row[k][name] for k in family),
                                           v.double().flatten(1).mean(1).numpy(), atol=1.e-6)
    return row


def finish(items, name, mode, count):
    # Aggregate support first so partitions sum to the previously reported whole-image mean.
    grouped, chips = [], []
    for region in items[0]:
        scores = {k: np.mean([r[region][k] for r in items], axis=0) for k in (*METHODS, "weight")}
        assert len(scores["weight"]) == count
        w = float(scores["weight"].mean())
        part = scores["paired"]-scores["direct"]
        draws = np.random.default_rng(401111).integers(count, size=(5000, count))
        lower, upper = np.quantile(part[draws].mean(1), [.025, .975])
        grouped.append(dict(dataset=name, mode=mode, region=region, n=count, coverage=w,
                            tiles_with_pixels=int((scores["weight"] > 0).sum()),
                            **{k: float(scores[k].mean()/w) if w else "" for k in METHODS},
                            delta=float(part.mean()/w) if w else "", contribution=float(part.mean()),
                            low=lower, high=upper))
        for j in range(count):
            chips.append(dict(dataset=name, mode=mode, region=region, index=j,
                              **{k: float(v[j]) for k, v in scores.items()}))
    return grouped, chips


def export(grouped, chips, bounds, source, inputs):
    dest = p.RESULTS/"regions"
    p.save_csv(dest/(source+".csv"), grouped)
    p.save_csv(dest/(source+"_chips.csv"), chips)
    atomic_json(dest/(source+".json"), dict(anchors="training_clean_block_sd_quartiles_gray", bounds=bounds,
                inputs=inputs, code=file_hash(__file__), bootstrap_unit="one chip", bootstrap=5000,
                bootstrap_seed=401111, quantity="paired_minus_direct_contribution_to_full_image_ssim",
                notes="Post-hoc diagnostics only. Per-chip values are divided by all valid SSIM centers."))


@torch.no_grad()
def mstar(cfg):
    data = p.development(cfg)
    bounds = scale_bounds(data["train"])
    opts = cfg["local_preconditioning"]
    seed, level = opts["test_seed"], opts["level"]
    ref = p.read_json(p.RESULTS/"test/protocol.json")
    meta, raw = evaluate.read(cfg, "test", "raw", level, seed, "clean")
    if meta != ref["common"]:
        raise ValueError("Test inputs changed")
    original = raw["output"]
    masks = roi_maps(original, bounds)
    summary, details = [], []
    for mode, keys in (("clean", ["clean"]), ("fixed", [k for k in meta["groups"] if k != "clean"])):
        all_rows = []
        for key in keys:
            fields = {}
            for method in METHODS:
                stamp, cache = evaluate.read(cfg, "test", method, level, seed, key)
                if (stamp["ids"] != meta["ids"] or stamp["fields"] != meta["fields"]
                        or stamp["weights"] != ref["runs"][method+"_120"]["weights"]):
                    raise ValueError("Unpaired observations")
                maps = torch.cat([ssim_map(a, b) for a, b in zip(cache["output"].split(16),
                                                                 original.split(16), strict=True)])
                torch.testing.assert_close(maps.flatten(1).mean(1), cache["scores"]["ssim"], atol=3e-6, rtol=1.e-6)
                fields[method] = maps
            all_rows.append(statistics(fields, masks))
        a, b = finish(all_rows, "MSTAR", mode, len(original))
        summary.extend(a)
        details.extend(b)
    export(summary, details, bounds, "mstar", ref["details"])


@torch.no_grad()
def transfers(cfg, data, device, root):
    bounds = scale_bounds(data["train"])
    meta = p.read_json(p.folder(cfg)/"external/protocol.json")
    opts = cfg["local_preconditioning"]
    batch, level = opts["eval_batch"], opts["level"]
    summary, details = [], []
    with evaluation_arithmetic("strict_fp32"):
        nets = {key: fit.load(cfg, data, key, device) for key in METHODS}
        for j, (name, x, noisy, spec) in enumerate(external.sources(root)):
            if meta[name] != spec:
                raise ValueError("Cohort or crop version changed")
            z = readout.fields(x, external.SEED+1000*(1+j), 48, device)
            images = {}
            for mode, inputs in (("clean", x), ("random_sign", noisy)):
                for method, net in nets.items():
                    cached = p.read_json(p.folder(cfg)/"external"/f"{name}_{mode}_{method}_{level}.json")
                    if (cached["identity"]["model"] != p.tensor_digest(net.state_dict().values())
                            or cached["identity"]["meta"] != json_hash(spec)):
                        raise ValueError("Wrong external model or data")
                    result = []
                    for i in range(0, len(x), batch):
                        s = slice(i, i+batch)
                        y = net(inputs[s].to(device), z[s].to(device), level)
                        reference = x[s].to(device)
                        # Use the same arithmetic and batch shape as the archived GPU measures.
                        for key, vals in measures(y, reference).items():
                            torch.testing.assert_close(vals.cpu(), torch.tensor(cached["metrics"][key][s]),
                                                       atol=0., rtol=0.)
                        maps = ssim_map(y, reference)
                        torch.testing.assert_close(maps.flatten(1).mean(1).cpu(),
                                                   torch.tensor(cached["metrics"]["ssim"][s]), atol=0., rtol=0.)
                        result.append(maps.cpu())
                    images[mode, method] = torch.cat(result)
                    print(name, mode, method, "verified", flush=True)
            # No target annotations enter either neural network.
            masks = roi_maps(x, bounds, rectangles(root, spec))
            for mode in ("clean", "random_sign"):
                fields = {method: images[mode, method] for method in METHODS}
                a, b = finish([statistics(fields, masks)], name, mode, len(x))
                summary.extend(a)
                details.extend(b)
    export(summary, details, bounds, "external", {k: json_hash(v) for k, v in meta.items()})
