"""Account for how DDIM mixes the fixed block mean and the initial state, without changing inference."""
from __future__ import annotations

import numpy as np
import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from ...semantic_reverse.paired_path import Schedule
from . import evaluate as ev, model, moments as mo, protocol as p, report


def weights(k, sigma):
    """Coefficients of u_initial and each occurrence of m in the final estimate.

    The neural correction and clipping error are additive realized terms. These
    coefficients alone are not total derivatives of a neural network.
    """
    if k.size(0) != len(sigma) or not torch.all(sigma > 0) or not torch.all(sigma[:-1] > sigma[1:]):
        raise ValueError("Need a positive decreasing reverse-time noise schedule")
    fraction = torch.cat((sigma[1:]/sigma[:-1], sigma.new_zeros(1)))
    ratio = fraction.reshape((len(sigma),)+(1,)*(k.ndim-1))
    q = ratio+(1-ratio)*k
    survival = torch.flip(torch.cumprod(q.flip(0), dim=0), (0,))
    following = torch.cat((survival[1:], torch.ones_like(q[:1])))
    injection = (1-q)*following
    torch.testing.assert_close(survival[0]+injection.sum(0), torch.ones_like(q[0]))
    return survival[0], injection


def coefficients(image, record, variant, sigma):
    s = mo.stats(image, record["window"])[1].double()
    if variant in ("condition", "direct"):
        k = s.new_ones((len(sigma),)+s.shape)
    else:
        k = mo.coefficients(*mo.maps(s, record, variant), sigma.reshape(-1, 1, 1, 1, 1))[0]
    initial, mean = weights(k, sigma)
    return torch.cat((initial[None], mean), 0).squeeze(2)


@torch.no_grad()
def summarize(cfg):
    meta = p.read_json(p.RESULTS/"test/protocol.json")
    protocol = meta["common"]
    train = p.read_json(p.RESULTS/"diagnosis.json")
    record = train["window_record"]
    if json_hash(record) != train["windows"]["8"] or record["window"] != 8:
        raise ValueError("Need the archived training knots")
    level = cfg["local_preconditioning"]["level"]
    _, process = p.audited(cfg, p.BASELINE, torch.device("cpu"))
    board = Schedule(process, level)
    if list(board.grid) != train["grid"]:
        raise ValueError("Wrong time grid")
    sigma = torch.tensor([board.ab[t][1]/(2*board.ab[t][0]) for t in board.grid], dtype=torch.float64)
    domain = p.RESULTS/"transport"
    groups = [key for key in protocol["groups"] if key != "clean"]
    source = p.read_json(p.RESULTS/"mechanism/protocol.json")
    if source["test"] != meta["details"]:
        raise ValueError("Inconsistent split")
    def read(method, route):
        spec, scores = ev.read(cfg, "test", method, level, protocol["seed"], route)
        report.check_alignment(protocol, spec)
        if spec["weights"] != meta["runs"][method+"_120"]["weights"]:
            raise ValueError("Unexpected model version")
        if method in model.CONDITIONAL and spec["statistics"] != json_hash(record):
            raise ValueError("Unexpected knots")
        return scores["output"]
    def means(x):
        return mo.tiles(x.double(), 8).mean(1)
    original = read("raw", "clean")
    attacked = {key: read("raw", key) for key in groups}
    rows, by_time, details = [], [], []
    for variant in model.METHODS:
        clean = read(variant, "clean")
        orig = coefficients(original, record, variant, sigma)
        group_values = {}
        for name in groups:
            y = attacked[name]
            output = read(variant, name)
            avg = .5*(orig+coefficients(y, record, variant, sigma))
            # A symmetric finite difference. The mean input change has two explicit
            # sources in u_final. Everything else includes changing P, F, r and clipping.
            perturbation = means(y-original)
            answer = means(output-clean)
            energy = perturbation.square()
            numerator = (avg*energy).sum((2, 3))
            group_values[name] = torch.cat((energy.sum((1, 2))[None],
                                            (answer*perturbation).sum((1, 2))[None],
                                            numerator), dim=0)
        for key in ("all", *ev.SOURCES):
            cases = [v for g, v in group_values.items() if key == "all" or g.startswith(key+"/")]
            pooled = torch.stack(cases).mean(0)
            den, obs, initial, *steps = (pooled.sum(1)/pooled[0].sum()).tolist()
            np.testing.assert_allclose(den, initial+sum(steps), atol=1.e-8)
            rows.append(dict(model=variant, group=key, n=len(original), origin=initial, explicit_mean=sum(steps),
                             early=sum(steps[:10]), late=sum(steps[10:]), final=steps[-1],
                             other=obs-1., observed=obs))
            if key == "all":
                for i, (t, value) in enumerate(zip(board.grid, steps, strict=True)):
                    by_time.append(dict(model=variant, step=i+1, level=t+1, sigma=float(sigma[i]), value=value))
                for j in range(len(original)):
                    details.append(dict(model=variant, index=j, energy=float(pooled[0, j]),
                                        dot=float(pooled[1, j]), initial=float(pooled[2, j]),
                                        early=float(pooled[3:13, j].sum()), late=float(pooled[13:, j].sum())))
                print(variant, rows[-1], flush=True)
    p.save_csv(domain/"summary.csv", rows)
    p.save_csv(domain/"per_step.csv", by_time)
    p.save_csv(domain/"chips.csv", details)
    atomic_json(domain/"protocol.json", dict(code=file_hash(__file__), test=meta["details"],
                grid=train["grid"], statistics=train["windows"]["8"], level=level, seed=protocol["seed"],
                unit="symmetric additive expansion weighted by input block-mean energy, not a gradient"))
