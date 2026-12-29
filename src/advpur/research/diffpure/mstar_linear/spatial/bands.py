"""Post-hoc decomposition of proposed edits into orthogonal spatial-frequency bands."""
from __future__ import annotations

from collections import defaultdict

import torch

from .....common.artifacts import atomic_json, file_hash
from .. import cross_read as cr, first_local, readout, resources
from . import audit, evaluation as ev, feasible, fit, gate, protocol as proto, reverse as rev
from . import summary

CUTS = (1/16, 1/8, 1/4)
CAL_SEED = 77101


def split(x):
    """Full-image, radial DFT partitions. The first band includes DC."""
    h, w = x.shape[-2:]
    k = torch.fft.fftfreq(h, device=x.device).square()[:, None]+torch.fft.fftfreq(w, device=x.device).square()
    steps = torch.bucketize(k, k.new_tensor(CUTS).square(), right=True)
    spectrum = torch.fft.fft2(x, norm="ortho")
    return torch.cat([torch.fft.ifft2(spectrum*(steps == i), norm="ortho").real for i in range(len(CUTS)+1)], 1)


def combine(observed, changes, coeff):
    if changes.shape[1] != len(coeff) or changes.shape[:1]+changes.shape[2:] != observed.shape[:1]+observed.shape[2:]:
        raise ValueError("Frequency weights and images do not agree")
    scale = torch.as_tensor(coeff, device=changes.device, dtype=changes.dtype)
    return (observed+(changes*scale[None, :, None, None]).sum(1, keepdim=True)).clamp(0, 1)


def calibrate(delta, change):
    """Fixed linear least-squares calibration, using PGD-10 training pairs only."""
    if delta.shape != change.shape or delta.ndim != 4:
        raise ValueError("Unpaired calibration")
    gram = change.double().square().mean((0, 2, 3))
    corr = -(change.double()*delta.double()).mean((0, 2, 3))
    if not gram.min() > 0:
        raise ValueError("No edit energy")
    values = {"uniform": torch.full_like(corr, float(corr.sum()/gram.sum())),
              "least_squares": corr/gram, "lower_error": (2*corr > gram).double()}
    return {k: v.tolist() for k, v in values.items()}


def energies(name, delta, changes, bias):
    """Overall RMS (not a mean over per-chip RMSs) to preserve squared-energy additivity."""
    d = split(delta.double())
    v = split(changes.double())
    b = split(bias.double())
    for x, y in ((d, delta), (v, changes), (b, bias)):
        torch.testing.assert_close(x.sum(1, keepdim=True), y.double(), atol=1.e-7, rtol=0)
        torch.testing.assert_close(x.square().sum(), y.double().square().sum(), atol=1.e-7, rtol=1.e-8)
    rows = []
    for i in range(len(CUTS)+1):
        before, edit, clean_bias = (t[:, i] for t in (d, v, b))
        error = before+edit
        g = (before*error).sum()/before.square().sum()
        paired_g = (before*(error-clean_bias)).sum()/before.square().sum()
        def rms(t):
            return float(t.square().mean().sqrt()*255)
        rows.append(dict(split=name, band=i, n=len(delta), input_rms=rms(before), edit_rms=rms(edit),
                         bias_rms=rms(clean_bias), output_rmse=rms(error), error_projection=float(g),
                         paired_projection=float(paired_g), orthogonal_rms=rms(error-g*before)))
    return rows


@torch.no_grad()
def produce(bundle, update, clean, disturbed, fields, refs, device):
    views = {}
    board = rev.Schedule(bundle["pur"].process, rev.LEVEL)
    for name, x in (("clean", clean), (cr.RESNET, disturbed)):
        result = []
        for sl in gate.batches(x):
            output = ev.render(bundle["pur"], board, update, "joint", x[sl].to(device), fields[sl].to(device),
                               [z[sl].to(device) for z in refs], bundle["calibration"], bundle["gain"])
            result.append(output[20].cpu())
        views[name] = torch.cat(result)
    return views


def controls(x, y, coefficients):
    changes = split(y-x)
    outputs = {"input": x, "joint": y}
    definitions = dict(coefficients)
    for i in range(len(CUTS)+1):
        definitions[f"only_{i}"] = [float(i == j) for j in range(len(CUTS)+1)]
        definitions[f"without_{i}"] = [float(i != j) for j in range(len(CUTS)+1)]
    for name, coeff in definitions.items():
        outputs[name] = combine(x, changes, coeff)
    return outputs


@torch.no_grad()
def run(cfg, device, arithmetic):
    splits, _ = proto.development(cfg)
    cal = splits["cal"]
    bundle = ev.setup(cfg, device, arithmetic, "dev")
    prior, earlier = audit.read_cache("dev", cfg)
    update = fit.load_update(proto.root(cfg), bundle["spec"], "joint", device)
    fields = readout.fields(cal.clean, CAL_SEED, proto.BATCH, device)
    images = produce(bundle, update, cal.clean, cal.observed, fields, proto.fields(cal.clean, "cal", device), device)
    coefficients = calibrate(split(cal.observed-cal.clean), split(images[cr.RESNET]-cal.observed))
    energy = energies("cal", cal.observed-cal.clean, images[cr.RESNET]-cal.observed, images["clean"]-cal.clean)
    print("training calibration", coefficients, flush=True)
    chips = bundle["chips"]
    images = produce(bundle, update, chips.clean, chips.observed, bundle["field"], bundle["references"], device)
    energy.extend(energies("dev", chips.observed-chips.clean, images[cr.RESNET]-chips.observed,
                           images["clean"]-chips.clean))
    results = defaultdict(lambda: dict(metrics={}, paths={}))
    for source, x in bundle["sources"].items():
        candidates = controls(x, images[source], coefficients)
        if source == "clean":
            normal = candidates
        for method, value in candidates.items():
            track = defaultdict(list)
            for sl in gate.batches(value):
                values = ev.score_images(value[sl].to(device), chips.clean[sl].to(device), bundle["readers"])
                for k, item in values.items():
                    track[k].append(item.cpu())
            record = ev.combine(track)
            record["change"] = first_local.rms(value-x)
            if method in ("input", "joint"):
                feasible.check(earlier[method]["metrics"][source], record)
            results[method]["metrics"][source] = record
            if source != "clean":
                results[method]["paths"][source, 20] = ev.direction(normal[method], value, x-chips.clean, chips.clean)
    scores, decisions = [], {}
    for source in bundle["sources"]:
        decisions[source] = {}
        for method, values in results.items():
            row, indicators = summary.summarize(values, results["input"], method, source, chips.labels)
            scores.append(row)
            decisions[source][method] = {k: "".join(map(str, indicators[k].int().tolist()))
                                          for k in (*cr.READERS, "strict", "improved")}
            print(source, method, row["correct"], "strict", row["strict"], "rmse", round(row["rmse"], 3))
    tables = {}
    for name, rows in (("bands_energy", energy), ("bands_dev", scores)):
        path = proto.RESULTS/(name+".csv")
        proto.save_csv(path, rows)
        tables[name] = file_hash(path)
    atomic_json(proto.RESULTS/"bands_dev.json", dict(scope="exploratory_development", code=file_hash(__file__),
                calibration=coefficients, cutoffs=CUTS, calibration_seed=CAL_SEED, tables=tables,
                parent=prior["tables"], success_masks=decisions))
