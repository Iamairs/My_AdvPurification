"""Image-space controls. Only the explicitly named diagnostics use test pairing or labels."""
from __future__ import annotations

from collections import defaultdict

import torch
from torch.nn import functional as F

from ..reference_mechanism.image_measures import measures
from . import cross_read as cr, first_geometry as fg, inference, specialist, validation

SEED = 28701


def rms(x):
    return 255*x.flatten(1).square().mean(1).sqrt()


@torch.no_grad()
def pixel_test(samples, net, device):
    """Same-noise differences and length-matched residual exchanges, for diagnosis only."""
    clean, adv = samples["clean"], samples[cr.RESNET]
    original = clean["image_raw"]
    displacement = adv["image_raw"]-original
    metrics, deltas, swaps = {}, {}, {}
    for tag in (*fg.EARLY, *fg.TRAJECTORY):
        x, y = clean["image_"+tag], adv["image_"+tag]
        delta = deltas[tag] = y-x
        metrics[tag] = dict(clean_bias=rms(x-original), pgd_error=rms(y-original), paired=rms(delta),
                            cosine=F.cosine_similarity(delta.flatten(1), displacement.flatten(1)))
    for pair in (("weak", "first"), ("ddim01", "ddim20")):
        equal = fg.equal_length(*(deltas[k] for k in pair))
        for base in pair:
            swaps[base] = {}
            anchor = clean["image_"+base]
            for k, d in zip(pair, equal, strict=True):
                mixed = (anchor+d).clamp(0, 1)
                feat = torch.cat([fg.features(net, part.to(device))[-1].cpu() for part in mixed.split(10)])
                swaps[base][k] = dict(feature=feat, rms=rms(mixed-anchor), before_clip=rms(d))
    return dict(metrics=metrics, swaps=swaps)


def local_stats(x):
    """One common spatial filter everywhere, without position inputs or class templates."""
    channels = [x]
    for size in (3, 7, 15):
        def avg(z):
            return F.avg_pool2d(z, size, stride=1, padding=size//2, count_include_pad=False)
        mean = avg(x)
        channels.extend([mean, (avg(x*x)-mean.square()).clamp_min(0).sqrt()])
    return torch.cat(channels, 1)


def fit_filter(data, target):
    scale = data.std(0, unbiased=False).clamp_min(1e-6)
    mean = data.mean(0)
    z = (data-mean)/scale
    gram = z.T @ z
    gram.diagonal().add_(.1)
    coef = torch.linalg.solve(gram, z.T @ (target-target.mean()))/scale
    return coef, target.mean()-mean @ coef


def train_filters(train, observed, clean_view, observed_view, device):
    """Fit local corrections on the train split, without classification scores or test images."""
    if not (train.shape == observed.shape == clean_view.shape == observed_view.shape):
        raise ValueError("Unpaired pixel training examples")
    n, _, h, w = train.shape
    rng = torch.Generator().manual_seed(SEED)
    indices = torch.randint(h*w, (n, 128), generator=rng)
    rows, targets = [], []
    for x, first in ((train, clean_view), (observed, observed_view)):
        for start in range(0, n, 10):
            sl = slice(start, start+10)
            idx = indices[sl]
            a, b = (local_stats(y[sl].to(device)) for y in (x, first))
            feats = torch.cat((a, b), 1).flatten(2)
            rows.append(feats.gather(2, idx[:, None].expand(-1, feats.shape[1], -1).to(device)).transpose(1, 2).cpu())
            targets.append((train[sl]-x[sl]).flatten(1).gather(1, idx))
    data = torch.cat(rows).flatten(0, 1).double()
    target = torch.cat(targets).flatten().double()
    return {key: fit_filter(x, target) for key, x in
            (("raw_local", data[:, :data.shape[1]//2]), ("with_first", data))}


def correct(images, features, params):
    coef, bias = params
    delta = F.conv2d(features, coef.to(images).view(1, -1, 1, 1), bias.to(images).view(1))
    return (images+delta).clamp(0, 1)


@torch.no_grad()
def local_test(samples, train, observed, sources, chips, net, device):
    filters = train_filters(train, observed, samples["train"]["pair"], samples["train_pgd"]["pair"], device)
    readers = {cr.RESNET: net, **{k: specialist.classifier_for(k, chips.fingerprint, device)[0]
                                 for k in inference.EXTRA_READERS}}
    result = {}
    # Only the negative control uses test class labels and another chip's estimate.
    donor = torch.arange(len(chips)).roll(10)
    if not torch.equal(chips.labels[donor], chips.labels) or (donor == torch.arange(len(chips))).any():
        raise ValueError("Expected interleaved classes for same-class exchange")
    for source, x in sources.items():
        field = samples[source]["pair"]
        tracks = defaultdict(lambda: defaultdict(list))
        for start in range(0, len(x), 10):
            sl = slice(start, start+10)
            a, clean, first, alternate = (v.to(device) for v in (x[sl], chips.clean[sl], field[sl], field[donor[sl]]))
            base = local_stats(a)
            images = dict(input=a, raw_local=correct(a, base, filters["raw_local"]))
            for key, view in (("with_first", first), ("donor_diagnostic", alternate)):
                images[key] = correct(a, torch.cat((base, local_stats(view)), 1), filters["with_first"])
            for key, output in images.items():
                if not output.isfinite().all():
                    raise ValueError("Invalid image")
                track = tracks[key]
                for name, metric in measures(output, clean).items():
                    track[name].append(metric.cpu())
                track["change"].append(rms(output-a).cpu())
                for reader, model in readers.items():
                    track[reader].append(validation.predictions(model, output).cpu())
        result[source] = {key: {m: torch.cat(v) for m, v in metrics.items()} for key, metrics in tracks.items()}
        print("local filter", source, {k: round(float(v["rmse"].mean()), 4) for k, v in result[source].items()}, flush=True)
    return dict(results=result, filters=filters, seed=SEED)
