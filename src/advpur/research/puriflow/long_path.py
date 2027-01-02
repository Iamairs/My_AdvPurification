"""Diagnose loss of classification on clean validation data over 20 ScoreOpt-O steps.

All mixing experiments below use the original clean observation. They are
counterfactual readouts on validation data only, never purification methods.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from ...common.artifacts import atomic_json
from ...common.data import make_dataset, dataset_fingerprint
from ...common.evaluation.arithmetic import evaluation_arithmetic
from ...common.models.classifier import load_classifier
from ..aaopt_puriflow import experiment as e, protocol as p, report, transfer
from ..diffpure.reference_mechanism.image_measures import measures
from .validation import path, subset


def lowpass(x):
    return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)


def rms(x):
    return x.flatten(1).square().mean(1).sqrt()


def interventions(original, final):
    """Keep local means fixed before clipping. Ordering alternates the ten classes."""
    low, src = lowpass(final), lowpass(original)
    local, observed = final-low, original-src
    target = rms(observed)
    def rescale(other):
        return other*(target/rms(other).clamp_min(1e-8)).view(-1, 1, 1, 1)
    return {
        "final": final,
        "original_detail": low + observed,
        "original_mean": src + local,
        "rescaled_detail": low + rescale(local),
        "other_class_detail": low + rescale(observed.roll(1, dims=0)),
        "same_class_detail": low + rescale(observed.roll(10, dims=0)),
    }


@torch.no_grad()
def analyze(net, y, ref, images, device):
    output = []
    for i in range(0, len(images), 16):
        clean = ref[i:i+16].to(device)
        raw = images[i:i+16].to(device)
        x = raw.clamp(0, 1)
        h = x-lowpass(x)
        target = clean-lowpass(clean)
        logits, features = e.read_features(net, x)
        _, original = e.read_features(net, clean)
        metrics = measures(x, clean)
        metrics.update(detail_rms=rms(h)*255, detail_cos=F.cosine_similarity(h.flatten(1), target.flatten(1)),
                       clip_fraction=(raw != x).float().flatten(1).mean(1),
                       mean_rmse=rms(lowpass(x)-lowpass(clean))*255)
        for k, v in features.items():
            baseline = original[k]
            metrics[k+"_rel"] = (v-baseline).norm(dim=1)/baseline.norm(dim=1).clamp_min(1e-8)
        metrics["pred"] = logits.argmax(1)
        output.append({k: a.cpu() for k, a in metrics.items()})
    values = {k:torch.cat([row[k] for row in output]) for k in output[0]}
    if not all(v.isfinite().all() for v in values.values()):
        raise ValueError("Nonfinite trajectory")
    pred = values["pred"]
    counts = pred.bincount(minlength=10)
    summary = dict(n=len(images), correct=int((pred==y).sum()),
                   **{k:float(v.mean()) for k, v in values.items() if k != "pred"},
                   **{"class_"+str(k):int(n) for k, n in enumerate(counts)})
    return summary, values


@torch.no_grad()
def run(device):
    x, y, ids = subset()
    if not torch.equal(y, y.roll(10)) or (y==y.roll(1)).any():
        raise ValueError("Donor order changed")
    pipe = p.Pipeline("mstar", device)
    prior = pipe.additive()
    cfg = p.r.sar.configuration()
    fp = dataset_fingerprint(make_dataset(cfg, "val", full=True))
    reader = cfg["classifier"]
    net, info = load_classifier(reader["checkpoint"], device, fp["classes"], expected_data=fp, settings=reader)
    if info["sha256"] != p.r.sar.READER:
        raise ValueError("Wrong validation classifier")
    mdsr = p.sr.load_mdsr(device)
    recipe, seed, batch = transfer.spec()["scoreopt"], p.settings()["seed"], p.settings()["batch_opt"]
    out = p.DOC / "mstar"
    val = p.r.sar.read_json(out / "validation_iosd.json")
    if (val["ids"] != ids or val["seed"] != seed or val["batch"] != batch or val["labels"] != y.tolist()
            or val["prior"] != pipe.hashes["prior"] or val["classifier"] != info["sha256"]):
        raise ValueError("Not the validation cohort used in the five-step study")
    rows, checks, details = [], [], []
    for sr in [0, 1]:
        init = torch.cat([p.sr.resize(b.to(device), mdsr).cpu() for b in x.split(batch)]) if sr else x
        parts = [path(prior, init[i:i+batch].to(device), seed+i, recipe).cpu()
                 for i in range(0, len(x), batch)]
        states = torch.cat((init[:, None], torch.cat(parts)), dim=1)
        def record(key, values):
            for i, uid in enumerate(ids):
                details.append(dict(sr=sr, condition=key, id=uid, label=int(y[i]),
                                    **{k:v[i].item() for k, v in values.items()}))
        for j, state in enumerate(states.unbind(1)):
            summary, values = analyze(net, y, x, state, device)
            record(f"step_{j}", values)
            rows.append(dict(sr=sr, step=j, **summary))
            if j % 5 == 0:
                print("clean val", sr, j, summary["correct"], "detail %.3f SSIM %.3f" %
                      (summary["detail_rms"], summary["ssim"]), flush=True)
        for key, state in interventions(x, states[:, -1]).items():
            summary, values = analyze(net, y, x, state, device)
            if key == "final" and any(rows[-1][k]!=v for k, v in summary.items()):
                raise ValueError("Different final image")
            record(key, values)
            checks.append(dict(sr=sr, condition=key, **summary))
            print("validation diagnostic", sr, key, summary["correct"], flush=True)
    report.store(out / "validation_path.csv", rows)
    report.store(out / "validation_detail.csv", checks)
    report.store(out / "validation_path_images.csv.gz", details)
    atomic_json(out / "validation_path.json", dict(**val, scoreopt=recipe, post_hoc=True,
                                                   source=p.r.rgb.code(__file__)))


if __name__ == "__main__":
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH):
        run(p.r.rgb.only_device())
