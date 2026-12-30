"""Verify per-image measurements and rebuild the paired analysis with Python and NumPy only."""
from __future__ import annotations

import csv
import gzip
import io
import json

import numpy as np

from .. import report as old
from . import SHORT_STEPS, STEP_LEVELS

DOC = old.DOC/"levels"
OUT = DOC/"results"
LEVELS = (5, 10, 20, 30, 40, 50, 60, 80, 100, 140, 180)
CONTROL_LEVELS = (20, 40)
N = old.N
Y = np.arange(N) % 10
ROUTES = old.ROUTES[:4]
DRAWS = ("test", "repeat")
CORE = ("first", "pair", "single", "target", "ddim", "guided", "inside", "sde", "sde_guided",
        "single_guided", "pair_guided", "ref100", "gen180")
EXTRA = ("legacy_first", "legacy_single", "legacy_target", "legacy_guided")
STEP_METHODS = ("short", "short_guided", "full", "full_guided")
FEATURES = ("pair", "single", "target", "legacy_single", "legacy_target")
MEASURES = ("rmse", "ssim", "edge_cos", "gap")


def code(values):
    old.hit(values)  # validate length, alphabet and type before decoding
    return np.fromiter(map(int, values), dtype=np.int8)


def name(phase, t, draw):
    return f"{phase}_{t:03d}_{draw}"


def phases(t):
    return ("ddim", "sde", "steps") if t in STEP_LEVELS else ("ddim", "sde")


def extract(folder):
    meta = old.read(folder/"manifest.json")
    run = old.digest(meta)
    decisions, measurements = {}, {}
    for t in LEVELS:
        for draw in DRAWS:
            for phase in phases(t):
                key = name(phase, t, draw)
                stored = old.read(folder/(key+".json"))
                record = stored["values"]
                if (stored["identity"] != run or stored["digest"] != old.digest(record)
                        or (record["phase"], record["level"], record["draw"]) != (phase, t, draw)):
                    raise ValueError("Wrong experiment or corrupted record at "+key)
                measurements[key] = {k: record["routes"][k].pop("quality") for k in ROUTES}
                decisions[key] = record
    control = old.read(folder/"endpoint.json")
    if control["identity"] != run or old.digest(control["values"]) != control["digest"]:
        raise ValueError("Cannot pair the no-generator control")
    decisions["endpoint"] = control["values"]
    for draw in DRAWS:
        key = "endpoint_"+draw
        stored = old.read(folder/(key+".json"))
        if stored["identity"] != control["digest"] or old.digest(stored["values"]) != stored["digest"]:
            raise ValueError("Corrupted endpoint control")
        record = stored["values"]
        measurements[key] = {k: record["routes"][k].pop("quality") for k in ROUTES}
        decisions[key] = record
    for level in CONTROL_LEVELS:
        prefix = f"direction_{level:03d}"
        control = old.read(folder/(prefix+".json"))
        if control["identity"] != run or old.digest(control["values"]) != control["digest"]:
            raise ValueError("Cannot pair the post-hoc directional control")
        decisions[prefix] = control["values"]
        for draw in DRAWS:
            key = name("direction", level, draw)
            stored = old.read(folder/(key+".json"))
            if stored["identity"] != control["digest"] or old.digest(stored["values"]) != stored["digest"]:
                raise ValueError("Corrupted post-hoc directional control")
            record = stored["values"]
            measurements[key] = {k: record["routes"][k].pop("quality") for k in ROUTES}
            decisions[key] = record
    return meta, decisions, measurements


def validate(meta):
    train = meta["training"]
    cfg = train["config"]
    hist = old.read(old.OUT/"protocol.json")
    src = hist["manifest"]
    prior = hist["evaluation"]["mirror"]["identity"]
    if (cfg["levels"] != list(LEVELS) or train["test"] != src["test"]
            or meta["test_ids"] != src["test_ids"] or old.digest(meta["test_ids"]) != train["test"]["ids"]
            or meta["labels"] != old.TRUTH or meta["classes"] != src["test_classes"]
            or train["training"]["per_class"] != [5000]*10 or train["training"]["test_exact_overlap"] != 0
            or train["training"]["prefix_images"] != src["training"]["images"]
            or train["prior"]["sha256"] != src["settings"]["score_sha256"]
            or meta["classifier"]["sha256"] != src["classifier"]["sha256"]
            or any(src["fixed"]["records"][k] != meta["raw"][k] for k in ROUTES)
            or any(meta["fields"][k] != prior["fields"][k] for k in DRAWS)
            or meta["sde"]["sde"]["score_type"] != "score_sde" or meta["sde"]["sde"]["dt"] != .001):
        raise ValueError("Inconsistent cohort, training set, classifier, diffusion prior or fields")
    for q, e in [(t, t) for t in LEVELS]+[(100, 180)]:
        reader = meta["readers"][f"q{q:03d}_e{e:03d}"]
        spec = reader["identity"]["settings"]
        if (reader["identity"]["manifest"] != old.digest(train) or (spec["actual"], spec["condition"]) != (q, e)
                or [r["epoch"] for r in reader["trace"]] != list(range(1, 61))):
            raise ValueError("Wrong or incomplete MLP")


def arrays(meta, decisions, measurements):
    """Preserve dimensions [noise draw, clean or attack, original image] until paired reduction."""
    validate(meta)
    pred, quality = {}, {}
    for t in LEVELS:
        methods = ("raw", *CORE) + (EXTRA if t == 180 else ())
        if t in STEP_LEVELS:
            methods += STEP_METHODS
        for k in methods:
            pred[t, k] = np.empty((2, 4, N), dtype=np.int8)
            if k not in FEATURES:
                quality[t, k] = {m: np.zeros((2, 4, N)) for m in MEASURES}
        for j, draw in enumerate(DRAWS):
            keys = [name(phase, t, draw) for phase in phases(t)]
            dk, sk = keys[:2]
            if (decisions[dk]["steps"] != min(t, 20) or decisions[sk]["steps"] != t
                    or decisions[dk]["sigma255"] != decisions[sk]["sigma255"]):
                raise ValueError("Wrong level or reverse-step count")
            if t in STEP_LEVELS and decisions[keys[-1]]["steps"] != [SHORT_STEPS, t]:
                raise ValueError("Wrong DDIM grids")
            for r, route in enumerate(ROUTES):
                group = [decisions[k]["routes"][route] for k in keys]
                d, s = group[:2]
                if (d["pred"]["raw"] != meta["raw"][route]["original"]
                        or any(d["pred"]["target"] != v["pred"]["target"] or d["target"] != v["target"]
                               for v in group[1:])
                        or not 0 <= s["clip"] < 1):
                    raise ValueError("DDIM and SDE inputs or references differ")
                if t in (100, 180):
                    same = "ref100" if t == 100 else "gen180"
                    if d["images"]["guided"] != d["images"][same]:
                        raise ValueError("Mismatched endpoints at the common anchor")
                codes = {k: v for record in group for k, v in record["pred"].items()}
                measured = {k: v for phase in keys for k, v in measurements[phase][route].items()}
                if (set(codes) != set(methods) or set(measured) != set(methods)-set(FEATURES)
                        or set(measured) != {k for record in group for k in record["images"]}):
                    raise ValueError("Incomplete methods")
                for k in methods:
                    pred[t, k][j, r] = code(codes[k])
                    if k in FEATURES:
                        continue
                    values = measured[k]
                    if set(values) != set(MEASURES[:3+(r > 0)]):
                        raise ValueError("Incomplete image metrics")
                    for metric, v in values.items():
                        if len(v) != N or not np.isfinite(v).all():
                            raise ValueError("Invalid per-image metrics")
                        quality[t, k][metric][j, r] = v
    if not np.array_equal(pred[180, "ref100"], pred[100, "gen180"]):
        raise ValueError("Reference 100/100 with generator 180 should be identical in both directions")
    pred[0, "direct"] = np.empty((2, 4, N), dtype=np.int8)
    quality[0, "direct"] = {m: np.zeros((2, 4, N)) for m in MEASURES}
    if decisions["endpoint"]["parent"] != old.digest(meta):
        raise ValueError("Mismatched no-generator control")
    for j, draw in enumerate(DRAWS):
        key = "endpoint_"+draw
        for i, route in enumerate(ROUTES):
            def image(t, method):
                return decisions[name("ddim", t, draw)]["routes"][route]["images"][method]
            if image(180, "ref100") != image(100, "gen180"):
                raise ValueError("Anchor pixels differ")
            control = decisions[key]["routes"][route]
            baseline = decisions[name("ddim", 100, draw)]["routes"][route]
            if (control["target"] != baseline["target"] or control["label"] != baseline["pred"]["target"]
                    or control["replay180"] != baseline["pred"]["gen180"] or control["max_change"] > 6.001):
                raise ValueError("Different CPU control input, reference or update")
            pred[0, "direct"][j, i] = code(control["pred"])
            item = measurements[key][route]
            if set(item) != set(MEASURES[:3+(i > 0)]):
                raise ValueError("Incomplete control measurements")
            for k, data in item.items():
                if len(data) != N or not np.isfinite(data).all():
                    raise ValueError("Invalid control measurements")
                quality[0, "direct"][k][j, i] = data
    return pred, quality


def history(pred):
    saved = old.read(old.OUT/"sensitivity.json")
    if saved["digest"] != old.digest(saved["data"]):
        raise ValueError("Corrupted historical decisions")
    rows = saved["data"]["replacement"]["mirror"]["records"]
    for k, key in (("small_legacy", "strong_target"), ("small_legacy_guided", "strong_guided"),
                   ("small_target", "matched_target"), ("small_ref100", "matched_guided"),
                   ("old_ddim", "ddim20")):
        pred[180, k] = np.array([[code(rows[r][field]["decisions"][key]) for r in ROUTES]
                                 for field in ("predictions", "repeat")])
    if not np.array_equal(pred[180, "old_ddim"], pred[180, "ddim"]):
        raise ValueError("Old comparison does not reproduce the same DDIM classifications")


def resample(seed, n):
    """One bootstrap draw reuses each original ID for all attacks, paths, models and seeds."""
    rng = np.random.default_rng(seed)
    idx = 10*rng.integers(20, size=(n, N)) + Y
    weights = np.zeros((n, N), dtype=np.int16)
    np.add.at(weights, (np.arange(n)[:, None], idx), 1)
    return weights.astype(float)/N


def pct(x):
    return round(100*float(np.mean(x)), 5)


def summary(p):
    if p.shape != (2, 4, N):
        raise ValueError("Treat the two draws and three attacks as repeated observations")
    hit = p == Y
    adv = hit[:, 1:]
    return dict(clean=pct(hit[:, 0]), pgd=pct(adv[:, 0]), fgsm=pct(adv[:, 1]), aa=pct(adv[:, 2]),
                mean=pct(adv), draw1=pct(adv[0]), draw2=pct(adv[1]),
                clean_draw1=pct(hit[0, 0]), clean_draw2=pct(hit[1, 0]),
                adv_correct=int(adv.sum()), all_six=int(adv.all(axis=(0, 1)).sum()),
                attack_drop=round(pct(hit[:, 0])-pct(adv), 5))


def contrast_rows(t):
    here = [
        ("single", "first"), ("pair", "first"), ("target", "single"), ("target", "first"),
        ("target", "pair"), ("ddim", "first"), ("guided", "ddim"), ("guided", "first"),
        ("guided", "target"), ("guided", "single_guided"), ("guided", "pair_guided"),
        ("single_guided", "ddim"), ("single_guided", "first"), ("single_guided", "single"),
        ("pair_guided", "ddim"), ("inside", "ddim"), ("inside", "guided"),
        ("sde", "first"), ("sde", "ddim"), ("guided", "sde"), ("inside", "sde"),
        ("sde_guided", "sde"), ("sde_guided", "guided"), ("guided", "ref100"),
        ("guided", "gen180"), ("ref100", "ddim"),
    ]
    for left, right in here:
        yield (t, left), (t, right)
    for k in ("first", "single", "target", "ddim", "single_guided", "guided", "inside", "sde", "sde_guided"):
        for anchor in (100, 180):
            if t != anchor:
                yield (t, k), (anchor, k)
        if k != "sde":
            yield (t, k), (100, "sde")
    yield (t, "gen180"), (180, "ddim")
    yield (t, "ref100"), (180, "ref100")
    yield (t, "gen180"), (180, "ref100")
    yield (t, "guided"), (180, "legacy_guided")
    yield (t, "ref100"), (0, "direct")
    yield (t, "ref100"), (100, "target")
    yield (t, "ref100"), (100, "sde")
    yield (t, "ref100"), (100, "guided")
    yield (t, "ref100"), (t, "sde")
    yield (t, "target"), (t, "sde")
    if t in STEP_LEVELS:
        for k in ("short", "full"):
            yield (t, k), (t, "ddim")
            yield (t, k+"_guided"), (t, "guided")
            yield (t, k+"_guided"), (t, k)
        yield (t, "full"), (t, "sde")
    if t == 180:
        for a, b in (("ref100", "small_ref100"), ("legacy_target", "small_legacy"),
                     ("legacy_guided", "small_legacy_guided"), ("ref100", "legacy_guided")):
            yield (180, a), (180, b)
        yield (100, "target"), (180, "small_target")
        yield (100, "target"), (180, "legacy_target")


def contrast(pred, a, b):
    left, right = pred[a] == Y, pred[b] == Y
    gap = left.astype(float)-right
    adv = gap[:, 1:]
    row = dict(level=a[0], method=a[1], base_level=b[0], base=b[1], points=pct(adv),
               gained=int((adv > 0).sum()), lost=int((adv < 0).sum()),
               clean_points=pct(gap[:, 0]), clean_gained=int((gap[:, 0] > 0).sum()),
               clean_lost=int((gap[:, 0] < 0).sum()), draw1=pct(adv[0]), draw2=pct(adv[1]))
    return row, adv.mean(axis=(0, 1))


def quality_row(q, acc, clean_hit, raw_hit):
    adv = acc[:, 1:]
    eligible = clean_hit[:, None] & ~raw_hit
    clean = acc[:, 0]
    values = dict(clean_lost=int((clean_hit & ~clean).sum()), clean_gained=int((~clean_hit & clean).sum()),
                  eligible=int(eligible.sum()), recovered=int((eligible & adv).sum()))
    for metric, x in q.items():
        values[metric] = round(float(x[:, 1:].mean()), 6)
        if metric != "gap":
            values["clean_"+metric] = round(float(x[:, 0].mean()), 6)
    return values


def image_error(q):
    """Split mean squared error, including the signed interaction, under matched randomness."""
    clean = q["rmse"][:, :1]
    perturbed = q["rmse"][:, 1:]
    response = q["gap"][:, 1:]
    if (np.any(np.abs(clean-response) > perturbed+2.e-6)
            or np.any(perturbed > clean+response+2.e-6)):
        raise ValueError("Triangle inequality failed for paired image errors")
    a, b, c = (float(np.mean(v*v)) for v in (clean, response, perturbed))
    return dict(clean_mse=round(a, 6), gap_mse=round(b, 6), interaction=round(c-a-b, 6),
                attacked_mse=round(c, 6), ssim_p10=round(float(np.quantile(q["ssim"][:, 1:], .1)), 6),
                rmse_p90=round(float(np.quantile(perturbed, .9)), 6))


def image_intervals(quality, weights, best_sde):
    """Paired per-ID changes in image fidelity for matched starts, guidance and iteration count."""
    rows, values = [], []
    contrasts = []
    for t in LEVELS:
        for k in ("first", "ddim", "guided", "inside", "sde", "sde_guided"):
            for b in (100, 180):
                if t != b:
                    contrasts.append(((t, k), (b, k)))
        for k, b in (("guided", "ddim"), ("inside", "ddim"), ("sde_guided", "sde"),
                     ("guided", "sde"), ("guided", "first")):
            contrasts.append(((t, k), (t, b)))
        if t in STEP_LEVELS:
            for k in ("full", "short"):
                contrasts.extend([((t, k), (t, "ddim")), ((t, k+"_guided"), (t, "guided"))])
        contrasts.extend([((t, "ref100"), (0, "direct")), ((t, "ref100"), (180, "ref100")),
                          ((t, "ref100"), (100, "guided")), ((t, "ref100"), (100, "sde")),
                          ((t, "ref100"), (t, "sde")), ((t, "ref100"), (LEVELS[0], "raw"))])
        for k in ("first", "ddim", "single_guided", "guided", "inside", "ref100", "sde_guided"):
            contrasts.append(((t, k), (best_sde, "sde")))
    for a, b in dict.fromkeys(contrasts):
        for metric in MEASURES:
            diff = quality[a][metric][:, 1:]-quality[b][metric][:, 1:]
            values.append(diff.mean(axis=(0, 1)))
            rows.append(dict(level=a[0], method=a[1], base_level=0 if b[1] == "raw" else b[0], base=b[1], metric=metric,
                             change=round(float(diff.mean()), 6), positive=int((diff > 0).sum()),
                             negative=int((diff < 0).sum())))
    samples = weights @ np.stack(values).T
    for row, (low, high) in zip(rows, np.quantile(samples, [.025, .975], axis=0).T, strict=True):
        row.update(low=round(float(low), 6), high=round(float(high), 6))
    return rows


def correction(t, k, base, target, pred, quality):
    new, prev, ref = (pred[v][:, 1:] for v in ((t, k), base, target))
    gained = (prev != Y) & (new == Y)
    lost = (prev == Y) & (new != Y)
    wrong = ref != Y
    disagreement = prev != ref
    out = dict(level=t, method=k, base_level=base[0], base=base[1], ref_level=target[0], ref=target[1],
               gained=int(gained.sum()), lost=int(lost.sum()), followed_wrong=int((lost & (new == ref)).sum()),
               base_correct_ref_wrong=int(((prev == Y) & wrong).sum()),
               base_wrong_ref_correct=int(((prev != Y) & ~wrong).sum()),
               disagreement=int(disagreement.sum()), followed_in_disagreement=int((disagreement & (new == ref)).sum()),
               agree_ref=pct(new == ref))
    joint = gained.copy()
    for metric in MEASURES[:3]:
        delta = quality[t, k][metric][:, 1:] - quality[base][metric][:, 1:]
        out["delta_"+metric] = round(float(delta.mean()), 6)
        joint &= delta < 0 if metric == "rmse" else delta > 0
    out["gained_all_metrics"] = int(joint.sum())
    return out


def held_out(pred, methods=CORE, quality=None):
    """Pick a level only on the other half of each class. Keep every ID's six decisions together."""
    folds = (np.arange(N)//10) % 2
    rows = []
    for key in methods:
        result = np.empty((2, 4, N), dtype=np.int8)
        selected = {m: np.zeros((2, 3, N)) for m in MEASURES}
        picks = {}
        for held in (0, 1):
            fit_ids = folds != held
            choice = max(LEVELS, key=lambda t: int((pred[t, key][:, 1:] == Y)[:, :, fit_ids].sum()))
            result[:, :, ~fit_ids] = pred[choice, key][:, :, ~fit_ids]
            if quality is not None and key not in FEATURES:
                for m in MEASURES:
                    selected[m][:, :, ~fit_ids] = quality[choice, key][m][:, 1:, ~fit_ids]
            picks[f"for_fold{held}"] = choice
        measures = {m: round(float(v.mean()), 6) if quality is not None and key not in FEATURES else ""
                    for m, v in selected.items()}
        rows.append(dict(method=key, **picks, **summary(result), **measures))
    return rows


def intervention(meta, decisions, measurements, pred, weights, level):
    """Within each start, pair controls to the DDIM endpoint guided by the 100/100 reference."""
    control = decisions[f"direction_{level:03d}"]
    if (control["parent"] != old.digest(meta) or control["level"] != level or control["reference"] != 100):
        raise ValueError("Wrong intervention identity")
    runs = [decisions[name("direction", level, draw)]["routes"] for draw in DRAWS]
    metrics = [measurements[name("direction", level, draw)] for draw in DRAWS]
    if any(not 0 <= run[r]["max_gap"] <= 3.e-5 for run in runs for r in ROUTES):
        raise ValueError("RMS was not matched after clipping")
    methods = ("first", "ddim", "noise", "blur", "shuffled", "scaled_first")
    def values(k, m):
        data = np.asarray([[x[r][k][m] for r in ROUTES[1:]] for x in metrics])
        if data.shape != (2, 3, N) or not np.isfinite(data).all():
            raise ValueError("Invalid per-image control measurements")
        return data
    ref_ssim = values("ddim_guided", "ssim")
    rows = []
    for k in (*methods, *(m+"_guided" for m in methods), "inside100", "single100", "pair100",
              "first_single100", "inside_single100"):
        p = np.array([[code(x[r]["pred"][k]) for r in ROUTES] for x in runs])
        other = {"first": "first", "ddim": "ddim", "ddim_guided": "ref100"}.get(k)
        if other and not np.array_equal(p, pred[level, other]):
            raise ValueError("The paired reference condition changed")
        delta = (p == Y).astype(float)-(pred[level, "ref100"] == Y)
        gap = delta[:, 1:].mean(axis=(0, 1))
        lo, hi = np.quantile(100*weights @ gap, [.025, .975])
        q = {m: round(float(values(k, m).mean()), 6) for m in MEASURES}
        delta_ssim = (values(k, "ssim")-ref_ssim).mean(axis=(0, 1))
        sl, sh = np.quantile(weights @ delta_ssim, [.025, .975])
        change = np.mean([[x[r]["rms"][k] for r in ROUTES[1:]] for x in runs])
        rows.append(dict(level=level, method=k, **summary(p), delta_vs_guided=pct(gap), low=round(float(lo), 5),
                         high=round(float(hi), 5), displacement=round(float(change), 6), **q,
                         delta_ssim=round(float(delta_ssim.mean()), 6),
                         ssim_low=round(float(sl), 6), ssim_high=round(float(sh), 6)))
    return rows


def control_rows(meta, decisions, measurements, pred, weights):
    rows = []
    for t in CONTROL_LEVELS:
        for draw in DRAWS:
            key = name("direction", t, draw)
            paired = name("ddim", t, draw)
            target = name("ddim", 100, draw)
            for route in ROUTES:
                run = decisions[key]["routes"][route]
                if run["target"] != decisions[target]["routes"][route]["target"]:
                    raise ValueError("Wrong 100/100 target in controls")
                for k, base in (("first", "first"), ("ddim", "ddim"), ("ddim_guided", "ref100")):
                    if (run["images"][k] != decisions[paired]["routes"][route]["images"][base]
                            or measurements[key][route][k] != measurements[paired][route][base]):
                        raise ValueError("Control pixels or metrics changed")
        rows.extend(intervention(meta, decisions, measurements, pred, weights, t))
    return rows


def local_transfer(schedule):
    """At fixed current state, DDIM recomputes epsilon after the x0 edit. No later dynamics here."""
    n = schedule["N"]
    if (n, schedule["beta_min"], schedule["beta_max"]) != (1000, .1, 20.):
        raise ValueError("Expected the CIFAR linear VP schedule")
    alpha = np.r_[1., np.cumprod(1-np.linspace(schedule["beta_min"]/n, schedule["beta_max"]/n, n))]
    rows = []
    for level in LEVELS:
        grid = np.rint(np.linspace(0, level-1, min(level, 20))).astype(int)[::-1]+1
        active = grid[-10:]
        strength = 6./len(active)
        for t, s in zip(active, [*active[1:], 0], strict=True):
            a, b = alpha[t], alpha[s]
            coefficient = np.sqrt(b)-np.sqrt(a*(1-b)/(1-a))
            rows.append(dict(level=level, current=int(t), next_level=int(s), strength255=strength,
                             coefficient=round(float(coefficient), 10),
                             immediate_bound255=round(float(strength*coefficient), 10)))
    return rows


def fidelity_vs_input(raw, raw_scores, restored, scores, weights):
    """Compare both images against the same clean original and keep all draws of an ID together."""
    if raw.shape != (2, 4, N) or restored.shape != (2, 3, N):
        raise ValueError("Missing input or restored predictions")
    eligible = (raw[:, :1] == Y) & (raw[:, 1:] != Y)
    correct = restored == Y
    better = np.ones_like(correct)
    changes = {}
    for metric in MEASURES[:3]:
        before, after = raw_scores[metric], scores[metric]
        if before.shape != raw.shape or after.shape != restored.shape:
            raise ValueError("Wrong original IDs in the image comparison")
        delta = after-before[:, 1:]
        changes[metric] = delta
        better &= delta < 0 if metric == "rmse" else delta > 0
    for i, route in enumerate(("mean", *ROUTES[1:])):
        subset = (slice(None), slice(i-1, i) if i else slice(None))
        fixed = eligible[subset] & correct[subset]
        row = dict(attack=route, total=int(fixed.size), accuracy=pct(correct[subset]),
                   eligible=int(eligible[subset].sum()), recovered=int(fixed.sum()),
                   better_all=int(better[subset].sum()), recovered_better_all=int((fixed & better[subset]).sum()))
        for metric, change in changes.items():
            d = change[subset]
            lo, hi = np.quantile(weights @ d.mean(axis=(0, 1)), [.025, .975])
            row[metric] = round(float(scores[metric][subset].mean()), 6)
            row[metric+"_change"] = round(float(d.mean()), 6)
            row[metric+"_low"] = round(float(lo), 6)
            row[metric+"_high"] = round(float(hi), 6)
            row[metric+"_improved"] = int((d < 0 if metric == "rmse" else d > 0).sum())
        yield row


def attack_fidelity(pred, quality, decisions, measurements, weights):
    """Raw input is a harder fidelity baseline than the high-noise DDIM or SDE result."""
    raw = (LEVELS[0], "raw")
    rows = []
    for t in CONTROL_LEVELS:
        keys = [name("direction", t, field) for field in DRAWS]
        for method in ("first", "first_guided", "ddim", "ddim_guided", "blur_guided"):
            labels = np.array([[code(decisions[k]["routes"][a]["pred"][method]) for a in ROUTES[1:]]
                               for k in keys])
            scores = {m: np.asarray([[measurements[k][a][method][m] for a in ROUTES[1:]] for k in keys])
                      for m in MEASURES[:3]}
            for record in fidelity_vs_input(pred[raw], quality[raw], labels, scores, weights):
                rows.append(dict(level=t, method=method, **record))
    return rows


def tables(meta, decisions, measurements):
    pred, quality = arrays(meta, decisions, measurements)
    history(pred)
    best_sde = max(LEVELS, key=lambda t: int((pred[t, "sde"][:, 1:] == Y).sum()))
    cfg = meta["training"]["config"]
    summaries, comparisons, fidelity, edits, samples = [], [], [], [], []
    for (t, method), p in pred.items():
        if (method == "raw" and t != LEVELS[0]) or method == "old_ddim":
            continue
        level = 0 if method == "raw" else t
        summaries.append(dict(level=level, method=method, **summary(p)))
        samples.append((p[:, 1:] == Y).mean(axis=(0, 1)))
        if (t, method) in quality:
            raw = pred[LEVELS[0], "raw"] == Y
            metrics = quality_row(quality[t, method], p == Y, raw[:, 0], raw[:, 1:])
            fidelity.append(dict(level=level, method=method, **metrics, **image_error(quality[t, method])))
    for t in LEVELS:
        baseline = [((t, k), (best_sde, "sde")) for k in ("first", "ddim", "single", "target",
                                                          "single_guided", "guided", "inside",
                                                          "ref100", "sde_guided")]
        for a, b in dict.fromkeys([*contrast_rows(t), *baseline]):
            if a == b:
                continue
            row, sample = contrast(pred, a, b)
            comparisons.append(row)
            samples.append(sample)
        for k, base, target in (
                ("guided", (t, "ddim"), (t, "target")), ("inside", (t, "ddim"), (t, "target")),
                ("single_guided", (t, "ddim"), (t, "single")), ("pair_guided", (t, "ddim"), (t, "pair")),
                ("sde_guided", (t, "sde"), (t, "target")), ("ref100", (t, "ddim"), (100, "target")),
                ("gen180", (180, "ddim"), (t, "target"))):
            edits.append(correction(t, k, base, target, pred, quality))
        if t == 180:
            edits.append(correction(t, "legacy_guided", (t, "ddim"), (t, "legacy_target"), pred, quality))
        if t in STEP_LEVELS:
            for k in ("short", "full"):
                edits.append(correction(t, k+"_guided", (t, k), (t, "target"), pred, quality))
    edits.append(correction(0, "direct", (LEVELS[0], "raw"), (100, "target"), pred, quality))
    edits[-1]["base_level"] = 0
    weights = resample(cfg["bootstrap_seed"], cfg["bootstrap_repeats"])
    values = 100*weights @ np.stack(samples).T
    limits = np.quantile(values, [.025, .975], axis=0).T
    for row, (low, high) in zip(summaries+comparisons, limits, strict=True):
        row.update(low=round(float(low), 5), high=round(float(high), 5))
    train_rows = []
    for key, item in meta["readers"].items():
        spec = item["identity"]["settings"]
        t = spec["condition"]
        d = decisions[name("ddim", t, DRAWS[0])]
        train_rows.append(dict(name=key, actual=spec["actual"], condition=t,
                               sigma255=round(decisions[name("ddim", spec["actual"], DRAWS[0])]["sigma255"], 5),
                               ddim_steps=d["steps"], sde_steps=t, loss_initial=item["trace"][0]["loss"],
                               loss_final=item["trace"][-1]["loss"], sha256=item["sha256"]))
    steps = []
    for t in STEP_LEVELS:
        for k, n in (("short", SHORT_STEPS), ("ddim", 20), ("full", t), ("sde", t)):
            for method in (k, "guided" if k == "ddim" else k+"_guided"):
                q = quality[t, method]
                steps.append(dict(level=t, method=method, steps=n, **summary(pred[t, method]),
                                  **{m: round(float(q[m][:, 1:].mean()), 6) for m in MEASURES}))
    return dict(accuracy=summaries, quality=fidelity, image_contrasts=image_intervals(quality, weights, best_sde),
                contrasts=comparisons, guidance=edits,
                cross_fit=held_out(pred, quality=quality), training=train_rows, reverse_steps=steps,
                intervention=control_rows(meta, decisions, measurements, pred, weights),
                attack_fidelity=attack_fidelity(pred, quality, decisions, measurements, weights),
                local_transfer=local_transfer(meta["sde"]["sde"]))


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def save(data):
    meta, decisions, measurements = data
    generated = tables(*data)
    OUT.mkdir(parents=True, exist_ok=True)
    for k, payload in (("protocol", meta), ("decisions", decisions)):
        (OUT/(k+".json")).write_text(json.dumps(payload, indent=2, ensure_ascii=False)+"\n",
                                     encoding="utf-8", newline="\n")
    compressed = json.dumps(measurements, separators=(",", ":"), allow_nan=False).encode()
    (OUT/"metrics.json.gz").write_bytes(gzip.compress(compressed, compresslevel=6, mtime=0))
    for key, rows in generated.items():
        (OUT/(key+".csv")).write_text(csv_text(rows), encoding="utf-8", newline="\n")
    stamps = {k: old.digest(v) for k, v in zip(("protocol", "decisions", "metrics"), data, strict=True)}
    (OUT/"digests.json").write_text(json.dumps(stamps, indent=2)+"\n", encoding="utf-8", newline="\n")


def load():
    files = [old.read(OUT/(key+".json")) for key in ("protocol", "decisions")]
    files.append(json.loads(gzip.decompress((OUT/"metrics.json.gz").read_bytes())))
    stamps = old.read(OUT/"digests.json")
    if any(old.digest(data) != stamps[key] for key, data in zip(("protocol", "decisions", "metrics"), files, strict=True)):
        raise ValueError("Archive checksum mismatch")
    return files


def verify():
    generated = tables(*load())
    for key, rows in generated.items():
        if (OUT/(key+".csv")).read_text(encoding="utf-8") != csv_text(rows):
            raise ValueError("Table changed: "+key)
    return generated
