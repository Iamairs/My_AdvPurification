"""Check the analytical preconditioner on the original DDIM trajectory, without fitting on val."""
from __future__ import annotations

from collections import defaultdict
import time

import torch

from .....common.artifacts import atomic_json, json_hash
from ...semantic_reverse.paired_path import Schedule
from .. import readout
from . import moments as mo, protocol as p


def matching_indices(v, m, s, w):
    """Permute scales within an image and within coarse brightness/edge strata."""
    n = len(v)
    patches = mo.tiles(v, w).view(n, w, w, -1)
    edge = (patches.diff(dim=1).abs().mean((1, 2))+patches.diff(dim=2).abs().mean((1, 2)))/2
    def quartile(a):
        z = a.flatten(1)
        return z.argsort().argsort()*4//z.shape[1]
    strata = (quartile(m)*4+quartile(edge)).long()
    rnd = torch.Generator(device=v.device).manual_seed(7421+w)
    order = torch.rand(strata.shape, device=v.device, generator=rnd)
    j = (strata+order).argsort()
    ids = strata.gather(1, j)
    next_j = j.roll(-1, 1)
    first = torch.where(ids != ids.roll(1, 1), torch.arange(j.shape[1], device=j.device), 0)
    first[:, 0] = 0
    next_j = torch.where(ids == ids.roll(-1, 1), next_j, j.gather(1, first.cummax(1).values))
    # Singleton strata keep their own scale. Every other stratum is cyclically permuted.
    return next_j.gather(1, j.argsort()), order.argsort()


class WindowTest:
    def __init__(self, x, y, record, shift):
        w = self.window = record["window"]
        self.shift = shift
        m, s = mo.stats(y, w, shift)
        self.mean = m
        self.centered = mo.tiles(x, w, shift)-m
        self.scales = dict(paired=mo.maps(s, record, "paired"),
                           gaussian=mo.maps(s, record, "gaussian"),
                           common=mo.maps(s, record, "global"))
        v = torch.roll(y, (-shift, -shift), (-2, -1)) if shift else y
        matched, random = matching_indices(v, m, s, w)
        for key, perm in (("matched", matched), ("random", random)):
            shuffled = s.flatten(1).gather(1, perm).view_as(s)
            self.scales[key] = mo.maps(shuffled, record, "paired")
        cuts = s.new_tensor(record["knots"])[[15, 31, 47], 1].sqrt()
        self.groups = torch.bucketize(s.contiguous(), cuts).flatten(1)

    def measure(self, u, sigma):
        d = mo.tiles(u, self.window, self.shift)-self.mean
        x = self.centered
        a, b, c = [(z*255**2).mean(1, keepdim=True) for z in (x*x, d*d, x*d)]
        metrics = {}
        for key, coeff in self.scales.items():
            k, _ = mo.coefficients(*coeff, sigma)
            metrics[key] = (a-2*c*k+b*k.square()).flatten(1).mean(1)
            if key == "paired":
                for j in range(4):
                    mask = self.groups == j
                    for name, value in (("b", b), ("c", c), ("kb", b*k)):
                        metrics[f"{name}{j}"] = (value.flatten(1)*mask).sum(1)
        return metrics


def decomposition(pred, clean):
    c, a = pred.chunk(2)
    damage, remaining = (c-clean)*255, (a-c)*255
    values = (damage.square(), remaining.square(), 2*damage*remaining, ((a-clean)*255).square())
    return {k: v.flatten(1).mean(1) for k, v in zip(("clean", "remaining", "cross", "total"), values)}


def summarize(rows, phase, n, grid):
    errors, linear = [], []
    for (k, w, shift), collected in sorted(rows.items()):
        metric = {key: torch.cat(value).double().cpu() for key, value in collected.items()}
        if not all(len(v) == n and v.isfinite().all() for v in metric.values()):
            raise ValueError("Incomplete moment diagnostic")
        index = dict(phase=phase, n=n, step=k+1, level=grid[k]+1)
        if w == 0:
            torch.testing.assert_close(metric["clean"]+metric["remaining"]+metric["cross"], metric["total"],
                                       atol=0.0005, rtol=1.e-5)
            errors.append(dict(**index, **{key: float(v.mean()) for key, v in metric.items()}))
            continue
        row = dict(**index, window=w, shift=shift)
        for key in ("paired", "common", "gaussian", "matched", "random"):
            row[key] = float(metric[key].mean())
            if key != "paired":
                diff = metric[key]-metric["paired"]
                row[key+"_delta"] = float(diff.mean())
                row[key+"_se"] = float(diff.std()/n**.5)
        for j in range(4):
            b = metric[f"b{j}"].sum()
            row[f"k_real{j}"] = float(metric[f"c{j}"].sum()/b)
            row[f"k_forward{j}"] = float(metric[f"kb{j}"].sum()/b)
        linear.append(row)
    return errors, linear


@torch.no_grad()
def diagnose(cfg, data, device):
    start = time.monotonic()
    opts = cfg["local_preconditioning"]
    records = {w: mo.fit(data["train"], w, opts["bins"]) for w in (4, 8, 16)}
    model, process = p.audited(cfg, p.BASELINE, device)
    board = Schedule(process, opts["level"])
    chips = data["val"]
    fields = readout.fields(chips.clean, opts["validation_seed"], 48, device)
    rows = defaultdict(lambda: defaultdict(list))
    def append(tag, values):
        for key, value in values.items():
            rows[tag][key].append(value)
    print("trajectory", len(chips), board.grid, "train-only moments ready", flush=True)
    batch = opts["eval_batch"]
    for i in range(0, len(chips), batch):
        x, y, z = [v[i:i+batch].to(device) for v in (chips.clean, chips.observed, fields)]
        tests = [WindowTest(x, y, records[w], shift) for w, shift in ((8, 0), (4, 0), (16, 0), (8, 4))]
        state = board.start(torch.cat((x, y)), torch.cat((z, z)))
        for k, t in enumerate(board.grid):
            a, b = board.ab[t]
            u = (state[len(x):]/a+1)/2
            for test in tests:
                append((k, test.window, test.shift), test.measure(u, b/(2*a)))
            eps = model(state, torch.full((len(state),), t, device=device, dtype=torch.long))[:, :1]
            state, pred = board.advance(state, eps, k)
            append((k, 0, 0), decomposition((pred+1)/2, x))
        if i % 100 == 0:
            print(i+len(x), "of", len(chips), round(time.monotonic()-start, 1), "seconds", flush=True)
    errors, linear = summarize(rows, "validation", len(chips), board.grid)
    p.save_csv(p.RESULTS/"trajectory.csv", errors)
    p.save_csv(p.RESULTS/"linear.csv", linear)
    atomic_json(p.RESULTS/"diagnosis.json", dict(**p.identity(cfg, data), grid=board.grid,
                mixture="75% PGD-10 + 25% unchanged", window_record=records[8],
                fields=p.tensor_digest([fields]), validation_seed=opts["validation_seed"],
                windows={k: json_hash(v) for k, v in records.items()}))
    for row in linear:
        if row["window"] == 8 and row["shift"] == 0:
            print(row["step"], *(f"{key}={row[key]:.3f}" for key in
                  ("common", "paired", "gaussian", "matched_delta", "matched_se", "k_real0", "k_forward0")), flush=True)
    print("damage, residual, cross, total", errors[0], errors[-1], flush=True)
