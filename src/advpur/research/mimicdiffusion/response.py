"""Post-hoc paired input sensitivity, with the same clean successes in both arms."""
from __future__ import annotations

import numpy as np


def components(delta, response):
    """Project the output change on the original perturbation in the displayed pixel domain."""
    if delta.shape != response.shape or delta.ndim != 2 or not len(delta):
        raise ValueError("Need paired flattened perturbations")
    d, v = delta.astype(np.float64), response.astype(np.float64)
    d2 = np.einsum("ij,ij->i", d, d)
    if not np.all(d2 > 0) or not np.isfinite(d).all() or not np.isfinite(v).all():
        raise ValueError("Invalid or zero perturbation")
    gain = np.einsum("ij,ij->i", v, d) / d2
    def rms(a):
        return np.sqrt(np.mean(a*a, axis=1))*255

    return dict(gain=gain, response=rms(v), orthogonal=rms(v-gain[:,None]*d))


def compare(data, raw, images, counts, method):
    """Select common clean hits once, then keep only views that changed the raw correct decision."""
    keys = ("diffpure", method)
    source = raw["input"]
    clean = source["hit"][0] & raw["diffpure"]["hit"][0] & raw[method]["hit"][0]
    use = clean & ~source["hit"][1:]
    if not use.any():
        raise ValueError("No paired attack successes")
    i, j = np.nonzero(use)
    y = np.asarray(data["labels"])
    d = images["input"][1:][i,j] - images["input"][0,j]
    d = d.reshape(len(i), -1)
    src = source["pred"][1:][i,j]
    payload = {}
    routes = ("pgd_8_255", "fgsm_8_255", "autoattack_8_255")
    for ix, route in enumerate(routes, 1):
        np.testing.assert_array_equal(source["pred"][ix], data["inputs"][route]["predictions"])
    for key in keys:
        v = images[key][1:][i,j] - images[key][0,j]
        pred = raw[key]["pred"][1:][i,j]
        values = components(d, v.reshape(len(i), -1))
        np.testing.assert_allclose(values["response"], raw[key]["paired_rmse"][1:][i,j], atol=2e-5, rtol=1e-6)
        payload[key] = dict(error=(pred != y[j]).astype(float), same_error=(pred == src).astype(float), **values)
    rows = []
    for n, (a, b) in enumerate(zip(i, j, strict=True)):
        row = dict(method=method, route=routes[a], id=data["ids"][b])
        for key, prefix in zip(keys, ("dp_", "method_"), strict=True):
            row.update({prefix+k: float(v[n]) for k, v in payload[key].items()})
        rows.append(row)

    # The number of eligible views per original varies. Resample originals, then form the ratio.
    weighted = counts @ use.sum(0)
    if (weighted == 0).any():
        raise ValueError("A resampled cohort has no eligible views")
    totals = dict(method=method, clean_ids=int(clean.sum()), used_ids=int(use.any(0).sum()), views=len(i))
    for metric, v in payload[method].items():
        dp = payload["diffpure"][metric]
        if metric in ("error", "same_error"):
            totals["method_"+metric+"_count"] = int(v.sum())
            totals["dp_"+metric+"_count"] = int(dp.sum())
        contrast = np.bincount(j, weights=v-dp, minlength=len(clean))
        lo, hi = np.quantile((counts @ contrast) / weighted, [.025, .975])
        for k, value in (("method", v.mean()), ("dp", dp.mean()), ("delta", (v-dp).mean()), ("low", lo), ("high", hi)):
            totals[k+"_"+metric] = float(value)
    return rows, totals
