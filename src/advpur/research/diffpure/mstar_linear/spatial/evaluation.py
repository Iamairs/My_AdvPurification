"""Evaluate fixed inputs only. References, prediction noise and test IDs are pinned separately."""
from __future__ import annotations

from collections import defaultdict

import torch
from torch.nn import functional as F

from .....common.artifacts import file_hash, json_hash
from ...reference_mechanism.image_measures import measures
from .. import cross_read as cr, first_local, inference, readout, sampled, specialist, validation
from ..resources import read_json, tensor_digest
from . import fit, gate, protocol as proto, reverse as rev

DEV_SEED = 35920
STEPS = (1, 5, 10, 15, 20)
CORE = ("input", "shared20", *rev.METHODS)
SWAPS = ("joint_empty", "joint_donor", "joint_shuffle", "joint_end", "joint_shift")
PLANS = {"dev": CORE+SWAPS, "dev_repeat": ("input", *rev.METHODS), "test": ("input", *rev.METHODS)}
QUALITY = ("rmse", "ssim", "bright_iou", "edge_cos")


def setup(cfg, device, arithmetic, plan):
    splits, identity = proto.development(cfg)
    calibration, meta = fit.local_record(cfg, identity)
    shared, reader = inference.load_trained("shared", device)
    pur = shared.purifier
    spec = fit.settings(pur, identity, meta, arithmetic)
    add = 13000 if plan == "dev_repeat" else 0
    if plan == "test":
        chips, sources, _ = cr.inputs(cfg, read_json(inference.RECORDS/"sample200.json"))
        previous = read_json(inference.RECORDS/"vgg_vit200.json")
        seed = sampled.settings(cfg)["seed"]
        field = readout.fields(chips.clean, seed, 48, device)
        if (chips.fingerprint != previous["protocol"]["dataset"] or previous["protocol"]["arithmetic"] != arithmetic
                or tensor_digest([field]) != previous["protocol"]["field"]
                or any(set(chips.ids) & set(part.ids) for part in splits.values())):
            raise ValueError("Wrong or overlapping linear test data")
        references = proto.fields(chips.clean, "test", device)
    else:
        chips = splits["dev"]
        sources = {"clean": chips.clean, cr.RESNET: chips.observed}
        seed = DEV_SEED+add
        field = readout.fields(chips.clean, seed, proto.BATCH, device)
        references = [readout.fields(chips.clean, proto.FIELD_SEEDS["dev"]+a+add, proto.BATCH, device)
                      for a in (0, proto.FIELD_OFFSET)]
    readers = {cr.RESNET: reader, **{k: specialist.classifier_for(k, splits["train"].fingerprint, device)[0]
                                    for k in cr.READERS if k != cr.RESNET}}
    if not torch.equal(chips.labels, torch.arange(10).repeat(len(chips)//10)):
        raise ValueError("Changed test order")
    order = dict(scope="sampled_fixed_input_transfer" if plan == "test" else "development",
                 name=plan, methods=list(PLANS[plan]), sources=list(sources), steps=list(STEPS),
                 ids=json_hash(chips.ids), count=len(chips), seed=seed, field=tensor_digest([field]),
                 references=[tensor_digest([z]) for z in references],
                 inputs={k: tensor_digest([x]) for k, x in sources.items()},
                 readers={k: (identity["reader"] if k == cr.RESNET else specialist.classifier_settings(k)["sha256"])
                          for k in readers}, training=file_hash(proto.RESULTS/"training.csv"),
                 models={k: v["sha256"] for k, v in read_json(proto.RESULTS/"training.json")["groups"].items()},
                 arithmetic=arithmetic, script=file_hash(__file__))
    return dict(pur=pur, spec=spec, calibration=calibration, readers=readers, sources=sources, chips=chips,
                field=field, references=references, gain=identity["training_gain"], order=order)


def matches_prior(grades, source):
    prior = read_json(inference.RECORDS/"vgg_vit200.json")["decisions"]["input"][source]["input"]
    for key in cr.READERS:
        if "".join(map(str, grades[key].tolist())) != prior[key]:
            raise ValueError("Unmatched archived classification")


def score_images(y, x, readers):
    if not y.isfinite().all() or y.shape != x.shape or y.min() < 0 or y.max() > 1:
        raise ValueError("Invalid output image")
    return dict(**{k: validation.predictions(net, y) for k, net in readers.items()}, **measures(y, x))


def direction(clean, attacked, delta, original=None):
    response = attacked-clean
    gain = rev.projection(response, delta)
    perp = response-gain[:, None, None, None]*delta
    values = dict(gain=gain, cosine=F.cosine_similarity(response.flatten(1), delta.flatten(1)),
                  paired_rms=first_local.rms(response), orthogonal=first_local.rms(perp))
    if original is not None:
        bias = clean-original
        error = attacked-original
        bias_gain = rev.projection(bias, delta)
        error_gain = rev.projection(error, delta)
        residual = error-error_gain[:, None, None, None]*delta
        # The paired difference alone can hide movement of the clean path towards the attack.
        values.update(bias_gain=bias_gain, error_gain=error_gain, residual_rms=first_local.rms(residual),
                      decomposition=(error_gain-bias_gain-gain).abs())
    return values


def shift(x, sign):
    return x.roll((8*sign, -8*sign), (-2, -1))


def render(pur, board, update, name, x, field, refs, calibration, gain, *, donor=None):
    if name == "input":
        return {20: x}
    method = name.split("_")[0]
    moved = name == "joint_shift"
    if moved:
        x, field = shift(x, 1), shift(field, 1)
        refs = [shift(z, 1) for z in refs]
    if method != "shared20" and rev.local_enabled(method) and name != "joint_empty":
        if name == "joint_donor" and donor is None:
            raise ValueError("Donor diagnostic requires a same-class different chip")
        maps = rev.context(pur, x, refs, gain, calibration, donor=donor if name == "joint_donor" else None,
                           shuffle=name == "joint_shuffle")
    else:
        maps = rev.empty_context(x)
    predictions = {}
    def record(k, view):
        if k+1 in STEPS:
            predictions[k+1] = shift(view, -1) if moved else view
    active = {19} if name == "joint_end" else None
    rev.trajectory(pur, update, board, x, field, maps, record=record, active=active)
    if len(predictions) != len(STEPS):
        raise ValueError("Incomplete trajectory")
    return predictions


def combine(pieces):
    return {key: torch.cat(values) for key, values in pieces.items()}


@torch.no_grad()
def evaluate_group(cfg, bundle, name, device, *, engine=render, supplied=None):
    """Use the actual model trajectory, retaining only per-chip diagnostics and ten thumbnails."""
    chips, sources = bundle["chips"], bundle["sources"]
    pur, readers = bundle["pur"], bundle["readers"]
    stepper = rev.Schedule(pur.process, rev.LEVEL)
    key = name.split("_")[0]
    update = supplied
    if key in rev.METHODS and supplied is None:
        update = fit.load_update(proto.root(cfg), bundle["spec"], key, device)
    use_donor = name == "joint_donor"
    if use_donor and not torch.equal(chips.labels, chips.labels.roll(10)):
        raise ValueError("Donor was not a same-class chip")
    sample = validation.example_indices(chips)
    tracking = defaultdict(lambda: defaultdict(list))
    results = defaultdict(lambda: defaultdict(list))
    thumbs = defaultdict(list)
    for sl in gate.batches(chips.clean):
        target = chips.clean[sl].to(device)
        field = bundle["field"][sl].to(device)
        refs = [z[sl].to(device) for z in bundle["references"]]
        for source, data in sources.items():
            x = data[sl].to(device)
            donor = data.roll(10, 0)[sl].to(device) if use_donor else None
            images = engine(pur, stepper, update, name, x, field, refs, bundle["calibration"], bundle["gain"],
                            donor=donor)
            if source == "clean":
                clean_views = images
            output = images[20]
            values = score_images(output, target, readers)
            values["change"] = first_local.rms(output-x)
            for metric, score in values.items():
                results[source][metric].append(score.cpu())
            for k, view in images.items():
                scores = dict(rmse=first_local.rms(view-target),
                              predicted=values[source if source != "clean" else cr.RESNET] if k == 20
                              else validation.predictions(readers[source if source != "clean" else cr.RESNET], view))
                if source != "clean":
                    scores.update(direction(clean_views[k], view, x-target, target))
                for metric, score in scores.items():
                    tracking[(source, k)][metric].append(score.cpu())
            ids = [i-sl.start for i in sample if sl.start <= i < sl.stop]
            if ids:
                thumbs[source].append((output[ids]*255).round().byte().cpu())
    data = {s: combine(metrics) for s, metrics in results.items()}
    paths = {k: combine(metrics) for k, metrics in tracking.items()}
    if name == "input" and bundle["order"]["name"] == "test":
        for source in sources:
            matches_prior(data[source], source)
    for item in (*data.values(), *paths.values()):
        if any(v.shape != (len(chips),) or not v.isfinite().all() for v in item.values()):
            raise ValueError("Nonfinite or incomplete score")
        if "decomposition" in item and float(item["decomposition"].max()) > 1.e-5:
            raise ValueError("Paired projection decomposition failed")
    return dict(metrics=data, paths=paths, sample=sample, images=combine(thumbs))
