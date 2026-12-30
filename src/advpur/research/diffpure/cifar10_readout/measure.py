"""Paired first-estimate geometry, RGB image metrics and feature readout."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ..mstar_linear.cross_attack import diagnostics as d, engine as e, probes as pr, response as r
from ..reference_mechanism import image_measures
from . import observation as obs

EXAMPLES = ("raw", "noise100", "first", "train_zero", "q140", "ddim01", "ddim10",
            "ddim20", "shared_guided")


def mean(x):
    if not x.numel():
        return None
    if not x.isfinite().all():
        raise ValueError("Nonfinite metric")
    return float(x.double().mean())


def rgb_metrics(x, clean):
    """Use the very same SSIM window independently in each color channel."""
    if x.shape != clean.shape or x.ndim != 4 or x.shape[1] != 3:
        raise ValueError("Unpaired RGB images")
    def mono(v):
        return v.reshape(len(x)*3, 1, *x.shape[-2:])
    ssim = image_measures.structural_similarity(mono(x), mono(clean)).view(len(x), 3).mean(1)
    edge = [image_measures.edges(mono(v)).reshape(len(x), -1) for v in (x, clean)]
    return dict(rmse=(x-clean).square().flatten(1).mean(1).sqrt()*255,
                ssim=ssim, edge_cos=F.cosine_similarity(*edge))


@torch.no_grad()
def describe(net, images, device, batch):
    """Original logits and the input to the original fc, no additional normalization."""
    features, raw = {}, {}
    for name, x in images.items():
        outputs = [e.descriptor(net, "resnet18", v.to(device)) for v in x.split(batch)]
        h, logits = (torch.cat([v[k].cpu() for v in outputs]) for k in range(2))
        if h.shape != (len(x), 512) or not logits.isfinite().all() or not h.isfinite().all():
            raise ValueError("Bad CIFAR features")
        features[name], raw[name] = h, logits.argmax(1)
    return features, raw


def probes(features, labels):
    if len(labels) != 500 or tuple(features) != obs.VIEWS:
        raise ValueError("Train one affine readout per domain on 500 clean images")
    return {k: pr.fit(v, labels, diagnostics=True) for k, v in features.items()}


def decision(net, views, bank, device, batch):
    features, raw = describe(net, views[0], device, batch)
    fc = e.linear(net, "resnet18")
    output = {}
    for k, h in features.items():
        logits = pr.decisions(h, bank[k], bank["raw"], fc)
        preds = {name: pr.encode(v.argmax(1)) for name, v in logits.items()}
        preds["original"] = pr.encode(raw[k])
        output[k] = preds
    for k, logits in views[2].items():
        output["shared_guided"][k] = pr.encode(logits.argmax(1))
    return features, output


def mc_recheck(net, views, bank, device, batch):
    feats, raw = describe(net, views[0], device, batch)
    second = {k: dict(probe=pr.encode(pr.scores(v, bank[k]).argmax(1)),
                      original=pr.encode(raw[k])) for k, v in feats.items()}
    for name, logits in views[2].items():
        second["shared_guided"][name] = pr.encode(logits.argmax(1))
    return second


def projection(delta, clean, current):
    valid = r.norm(delta) > 0
    if not valid.any():
        raise ValueError("No eligible paired inputs")
    details = []
    for k in current[1]:
        gain, ratio = r.projection(delta, current[1][k]-clean[1][k])
        post, post_ratio = r.projection(delta, current[0][k]-clean[0][k])
        details.append(dict(stage=k, nonzero=int(valid.sum()), pre_gain=mean(gain[valid]),
                            pre_ratio=mean(ratio[valid]), negative=int((gain[valid] < 0).sum()),
                            post_gain=mean(post[valid]), post_ratio=mean(post_ratio[valid])))
    return details


def interventions(net, device, batch, bank, clean, current):
    """The paired original is used only here and in measuring error."""
    delta = current[0]["raw"]-clean[0]["raw"]
    result = {}
    for k in ("first", "train_zero"):
        images = r.counterfactual(delta, clean[1][k], current[1][k])
        base = clean[0][k]
        lengths = [r.norm(images["matched_"+tag]-base) for tag in ("real", "frozen")]
        torch.testing.assert_close(*lengths, rtol=5.e-6, atol=1.e-6)
        features, _ = describe(net, images, device, batch)
        h = bank[k]
        outputs = {"pixel_"+key: pr.encode(pr.scores(v, h).argmax(1)) for key, v in features.items()}
        directions = pr.direction_controls(clean[3][k], current[3][k], features["frozen"], h)
        outputs.update({"feature_"+key: pr.encode(v.argmax(1)) for key, v in directions.items()})
        if (outputs["pixel_frozen"] != outputs["feature_frozen"] or
                outputs["feature_actual"] != current[4][k]["probe"]):
            raise ValueError("Classifier decisions do not match observation")
        result[k] = outputs
    return result


def hit(data, stage, labels, head="probe"):
    return pr.decode(data[4][stage][head]) == labels


def geometry(bank, clean, current, y):
    raw_pre = hit(clean, "raw", y)
    raw_post = hit(current, "raw", y)
    raw_signal = d.class_contrast(clean[3]["raw"], clean[3]["raw"], y)
    rows = []
    for stage in obs.VIEWS:
        h, v = clean[3][stage], current[3][stage]
        c, a = hit(clean, stage, y), hit(current, stage, y)
        g = pr.movement(h, v, bank[stage], y)
        if not torch.equal(g["ok"], c) or not torch.equal(g["crossed"], c & ~a):
            raise ValueError("Decision/margin inconsistency")
        common = c & raw_pre
        cc, aa, ca = (d.class_contrast(l, r_, y) for l, r_ in ((h, h), (v, v), (h, v)))
        if raw_signal <= 0:
            raise ValueError("Missing raw clean class signal")
        rows.append(dict(stage=stage, n=len(y), clean=int(c.sum()), correct=int(a.sum()),
                         crossed=int((c & ~a).sum()), fixed=int((~c & a).sum()), common=int(common.sum()),
                         raw_crossed=int((common & ~raw_post).sum()), now_crossed=int((common & ~a).sum()),
                         relative=mean(g["relative"]), shift=mean(g["length"]), between=bank[stage]["separation"],
                         within=bank[stage]["within"], clean_signal=cc, attack_signal=aa, cross_signal=ca,
                         clean_relative_to_raw=cc/raw_signal, within_attacked=aa/cc if cc > 0 else None,
                         clean_attacked=ca/cc if cc > 0 else None))
    return rows


def quality(clean, current, y):
    true = clean[0]["raw"]
    correct = hit(clean, "raw", y, "original")
    before = hit(current, "raw", y, "original")
    eligible = correct & ~before
    raw = rgb_metrics(current[0]["raw"], true)
    rows, flags = [], {}
    for k in obs.VIEWS:
        x = current[0][k]
        metrics = rgb_metrics(x, true)
        paired = hit(clean, k, y, "original")
        after = hit(current, k, y, "original")
        recovered = eligible & after
        m = {name: value < raw[name] if name == "rmse" else value > raw[name] for name, value in metrics.items()}
        joint = m["rmse"] & m["ssim"] & m["edge_cos"]
        rows.append(dict(stage=k, n=len(y), clean=int(paired.sum()), correct=int(after.sum()),
                         lost_clean=int((correct & ~paired).sum()), eligible=int(eligible.sum()),
                         recovered=int(recovered.sum()), improved=int(joint.sum()), strict=int((recovered & joint).sum()),
                         recovered_rmse=int((recovered & m["rmse"]).sum()),
                         **{name: mean(value) for name, value in metrics.items()},
                         **{"better_"+name: int(value.sum()) for name, value in m.items()}))
        flags[k] = {name: "".join("1" if b else "0" for b in values.tolist()) for name, values in m.items()}
    return rows, flags


def correction_effect(clean, current, labels):
    """Compare the two matched final images directly, irrespective of input distortion."""
    base, guided = (current[0][k] for k in ("ddim20", "shared_guided"))
    left, right = (rgb_metrics(x, clean[0]["raw"]) for x in (base, guided))
    gain = ~hit(current, "ddim20", labels, "original") & hit(current, "shared_guided", labels, "original")
    improved = {k: (right[k] < left[k] if k == "rmse" else right[k] > left[k]) for k in left}
    joint = torch.stack(list(improved.values())).all(0)
    return dict(n=len(labels), edit_rmse=mean((base-guided).square().flatten(1).mean(1).sqrt()*255),
                edit_max=float((base-guided).abs().max())*255, gains=int(gain.sum()),
                joint=int(joint.sum()), gains_joint=int((gain & joint).sum()),
                **{"delta_"+k: mean(right[k]-left[k]) for k in left},
                **{"better_"+k: int(v.sum()) for k, v in improved.items()})


def guidance(clean, current, y):
    old, ref, post = (pr.decode(current[4][k][name]) for k, name in (
        ("ddim20", "original"), ("shared_guided", "target"), ("shared_guided", "original")))
    lost = (old == y) & (post != y)
    good = (old != y) & (ref == y)
    return dict(n=len(y), before=int((old == y).sum()), reference=int((ref == y).sum()),
                single=int(hit(current, "shared_guided", y, "single").sum()), after=int((post == y).sum()),
                agree=int((post == ref).sum()), gained=int(((old != y) & (post == y)).sum()),
                lost=int(lost.sum()), lost_to_target=int((lost & (post == ref)).sum()),
                correct_target_only=int(good.sum()), corrected=int((good & (post == y)).sum()))
