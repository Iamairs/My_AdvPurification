"""Post-hoc checks for direction, clipping, and label information in the cached difference alone."""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT))
from advpur.common.artifacts import atomic_json, file_hash, json_hash, seed_everything
from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import first_geometry as fg, inference, readout, resources, sampled
from advpur.research.diffpure.mstar_linear.resources import read_json, tensor_digest
from scripts.research.diffpure.mstar_linear.describe_first import DOC, FOLDER, save
from scripts.research.diffpure.mstar_linear.probe_first import training_data


def pixel_probe(x, labels, inputs):
    """Dual form of the same ridge probe, operating on 16,384 pixels."""
    x = x.flatten(1).double()
    mu = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-5)*x.shape[1]**.5
    z = (x-mu)/scale
    y = F.one_hot(labels, 10).double()
    gram = z @ z.T
    gram.diagonal().add_(fg.PENALTY)
    weights = z.T @ torch.linalg.solve(gram, y-y.mean(0))
    return {k: ((v.flatten(1).double()-mu)/scale) @ weights+y.mean(0) for k, v in inputs.items()}


def matched_directions(clean, observed, labels):
    """Compare a true pair to two image interpolation directions at the same L2 length."""
    within, between = clean.roll(10, 0), clean.roll(1, 0)
    if not torch.equal(labels.roll(10), labels) or (labels.roll(1) == labels).any():
        raise ValueError("Expected ten alternating classes")
    def norm(x):
        return x.double().flatten(1).norm(dim=1).view(-1, 1, 1, 1)
    length = norm(observed-clean)
    if length.min() <= 0:
        raise ValueError("Zero paired difference")
    values = {"pgd": observed}
    for key, other in (("within", within), ("between", between)):
        ratio = length/norm(other-clean)
        if not (ratio <= 1).all():
            raise ValueError("Interpolation reference is closer than the target length")
        values[key] = clean+ratio.to(clean)*(other-clean)
        torch.testing.assert_close(norm(values[key]-clean), length, rtol=2e-6, atol=1e-7)
    return values


def project(delta, response):
    d = delta.double().flatten(1)
    r = response.double().flatten(1)
    if d.shape != r.shape or not (d.norm(dim=1) > 0).all() or not r.isfinite().all():
        raise ValueError("Expected a finite paired output and a nonzero displacement")
    gain = (d*r).sum(1)/d.square().sum(1)
    return dict(mean=float(gain.mean()), median=float(gain.quantile(.5)),
                negative=int((gain < 0).sum()), cosine=float(F.cosine_similarity(d, r).mean()))


@torch.no_grad()
def before_clip(pur, images, noise, actual, condition, device):
    """Use the official predictor, intercepting x0 immediately before the clip."""
    output = []
    for x, e in zip(images.split(10), noise.split(10), strict=True):
        x, e = x.to(device), e.to(device)
        t = torch.full((len(x),), condition-1, dtype=torch.long, device=device)
        ratio = fg.sigma(pur.process, actual)/fg.sigma(pur.process, condition)
        state = pur.process.q_sample(2*x-1, t, noise=e*ratio)
        def capture(pred):
            output.append(((pred+1)*.5).cpu())
            return pred
        pur.process.p_mean_variance(pur.noise_model, state, t, clip_denoised=True, denoised_fn=capture)
    value = torch.cat(output)
    if value.shape != images.shape:
        raise ValueError("Missing pre-clip images")
    return value


def directional_test(pur, test, pgd, field, baseline, device):
    inputs = {"clean": test.clean, **matched_directions(test.clean, pgd, test.labels)}
    rows = []
    for sign in (1, -1):
        for q, e in ((100, 100), (180, 180), (100, 180)):
            predicted = {key: before_clip(pur, x, sign*field, q, e, device) for key, x in inputs.items()}
            for r in ((100, 180) if q != e else (e,)):
                out = predicted
                if r != e:
                    frac = fg.sigma(pur.process, r)/fg.sigma(pur.process, e)
                    out = {key: torch.lerp(x+sign*fg.sigma(pur.process, q)*field, predicted[key], frac)
                           for key, x in inputs.items()}
                for key in ("pgd", "within", "between"):
                    d = inputs[key]-test.clean
                    raw = project(d, out[key]-out["clean"])
                    delta = out[key].clamp(0, 1)-out["clean"].clamp(0, 1)
                    final = project(d, delta)
                    if sign == 1 and key == "pgd" and e == 180:
                        tag = "ddim01" if q == 180 else ("first" if r == 180 else "weak")
                        paired = delta.flatten(1).square().mean(1).sqrt()*255
                        torch.testing.assert_close(paired, baseline[tag]["paired"], rtol=1e-5, atol=1e-4)
                    rows.append(dict(q=q, e=e, r=r, sign=sign, direction=key, n=len(d),
                                     **{"pre_"+k: v for k, v in raw.items()},
                                     **{"post_"+k: v for k, v in final.items()}))
            print("checked", q, e, sign, flush=True)
    return rows


def run(cfg, device, arithmetic):
    path = resolve_path(cfg["linear_retraining"]["output"])/FOLDER/"probe.pt"
    record = read_json(path.with_suffix(".json"))
    if file_hash(path) != record["sha256"]:
        raise ValueError("Unexpected first study inputs")
    baseline = torch.load(path, weights_only=True, map_location="cpu")
    protocol = baseline["protocol"]
    test, inputs, _ = sampled.inputs(cfg)
    orig, adv, labels, ids = training_data(cfg, read_json(inference.RECORDS/"training.json"))
    field = readout.fields(test.clean, sampled.settings(cfg)["seed"], 48, device)
    if (protocol != record["protocol"] or protocol["train_ids"] != json_hash(ids)
            or protocol["test_ids"] != json_hash(test.ids) or protocol["test_field"] != tensor_digest([field])
            or protocol["arithmetic"] != arithmetic or not torch.equal(labels, baseline["train"])
            or not torch.equal(test.labels, baseline["test"])):
        raise ValueError("Unmatched study")
    model, _ = inference.load_trained("shared", device)
    rows = directional_test(model.purifier, test, inputs[sampled.PGD], field, baseline["pixel"]["metrics"], device)
    numbers = []
    for key, features in (("paired_difference", adv-orig), ("clean", orig), ("train_pgd", adv)):
        views = inputs
        if key == "paired_difference":
            views = {k: v-test.clean for k, v in inputs.items() if k != "clean"}
        for route, logits in pixel_probe(features, labels, views).items():
            numbers.append(dict(train=key, test=route, n=len(test), correct=fg.count(logits, test.labels)))
    DOC.mkdir(exist_ok=True)
    save(DOC/"directions.csv", rows)
    save(DOC/"pixel_probes.csv", numbers)
    atomic_json(DOC/"response.json", dict(scope="post_hoc_controls_only", code=file_hash(__file__),
        original=record["sha256"], dataset=test.fingerprint,
        checksums={p: file_hash(DOC/p) for p in ("directions.csv", "pixel_probes.csv")}))
    print("checked", len(rows), "directional contrasts and", len(numbers), "pixel controls")


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose just one GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(cfg, torch.device("cuda:0"), dict(**policy, attention="math"))
