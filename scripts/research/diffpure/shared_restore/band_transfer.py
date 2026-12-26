"""Paired DCT decomposition of true and predicted corrections. Offline only, never a deployment input."""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.fft import dctn
import torch

import bands
import frozen
import panels
import study as s


def coefficients(x):
    return dctn(np.asarray(x, dtype=np.float64), type=2, axes=(-2, -1), norm="ortho", workers=2)


def products(truth, edits, selectors):
    """Energies in squared gray levels. Bands are disjoint, including the DC term."""
    if truth.ndim != 3 or edits.ndim != 4 or truth.shape != edits.shape[1:]:
        raise ValueError("Expected matched images and changes")
    n, h, w = truth.shape
    scale = 255.**2/(h*w)
    full = np.concatenate([truth[None], edits], axis=0)
    d = coefficients(full).reshape(len(full), n, -1)
    target = d[0]
    change = d[1:]
    def energy(x):
        return np.einsum("...ni,...ni->...i", x, x)
    a = energy(target)
    b = energy(change)
    cross = np.einsum("mni,ni->mi", change, target)
    stats = np.stack((np.broadcast_to(a, b.shape), b, cross), axis=1)
    if not np.all(np.sum(selectors, axis=0) == 1):
        raise ValueError("Bands overlap or do not partition the grid")
    out = stats @ selectors.T * scale
    np.testing.assert_allclose(out[:, 0].sum(1), np.sum(truth**2, dtype=np.float64)*scale, rtol=2e-7, atol=1e-10)
    np.testing.assert_allclose(out[:, 1].sum(1), np.sum(edits**2, axis=(1, 2, 3), dtype=np.float64)*scale,
                               rtol=2e-7, atol=1e-10)
    return out


def rows(rt, method, totals, n, changed):
    parts = []
    bins = list(zip(bands.FREQ, bands.FREQ[1:]))
    for (low, high), (error, change, inner) in zip(bins+[(0, 200)], [*totals.T, totals.sum(1)]):
        after = error + change - 2*inner
        parts.append(dict(route=rt, method=method, low=low, high=high, n=n, actual_edit=changed,
                          input_mse=error/n, output_mse=after/n, change_mse=change/n, projection=inner/n,
                          reduction=(2*inner-change)/n,
                          removed=inner/error if error > 0 else "",
                          optimal_multiplier=inner/change if change > 0 else "",
                          cosine=inner/(error*change)**.5 if error*change > 0 else ""))
    return parts


def comparison(standard, alt):
    # The mean inner product with the remaining error, relative to the nominal change.
    return np.mean(np.square(standard-alt), axis=(1, 2))*255**2


@torch.no_grad()
def main(plan):
    s.setup("cpu")
    root = s.DOC/"bands"/plan["tag"]
    data = panels.pack()
    ids = data["ids"]
    groups = {"foundation": ["pair", "spatial", "agree", "balanced"],
              "selected": ["integrated", plan["low"], "swap_off", "swap_shuffle", "recognition"]}
    meta = {g: frozen.metadata(g) for g in groups}
    locked = next(item for item in plan["models"] if item["group"] == "selected")
    if (meta["selected"]["model"]["entry"] != locked or any(
            g["ids"] != s.json_hash(ids) or g["panel"] != plan["panel"] for g in meta.values())):
        raise ValueError("Measurements do not match the primary panel")
    settings = dict(panel=plan["panel"], plan=s.json_hash(plan), methods=groups, frequencies=list(bands.FREQ),
                    sources={g: s.json_hash(v) for g, v in meta.items()},
                    code=s.signatures(__file__, bands.__file__, frozen.__file__), n=len(ids), scope="posthoc")
    s.paths.write_once(root/"protocol.json", settings)
    names = [name for keep in groups.values() for name in keep]
    selectors = np.stack([m.numpy() for m in bands.bands("cpu")]).astype(np.float64)
    results, changes = [], []
    start = time.monotonic()
    for rt, images in data["views"].items():
        total = np.zeros((len(names), 3, len(selectors)), dtype=np.float64)
        rms = {name: [] for name in groups["selected"][1:]}
        changed, count = 0, 0
        for j in range(0, len(ids), s.BS):
            sl = slice(j, j+s.BS)
            x, c = (v[sl, 0].numpy().astype(np.float64) for v in (images, data["views"]["clean"]))
            current = {}
            for g, keep in groups.items():
                sample = frozen.batch(meta[g], rt, j)
                if sample["ids"] != ids[sl]:
                    raise ValueError("Changed sample order")
                current.update({k: sample["pixels"][k][:, 0].numpy().astype(np.float64) for k in keep})
            delta = np.stack([current[k]-x for k in names])
            total += products(c-x, delta, selectors)
            for name in rms:
                rms[name].append(comparison(current["integrated"], current[name]))
            changed += int((c != x).any(axis=(1, 2)).sum())
            count += len(x)
            if j == 0:
                reference = bands.transform(torch.from_numpy(delta[0]))
                np.testing.assert_allclose(coefficients(delta[0]), reference.numpy(), atol=1e-11, rtol=1e-10)
        if count != len(ids):
            raise ValueError("Failed to account for every input")
        for key, accum in zip(names, total):
            results.extend(rows(rt, key, accum, count, changed))
        for k, values in rms.items():
            distance = np.sqrt(np.concatenate(values))
            changes.append(dict(route=rt, baseline="integrated", method=k, n=count, mean_rms=distance.mean(),
                                median_rms=np.median(distance), p90_rms=np.quantile(distance, .90),
                                p99_rms=np.quantile(distance, .99), identical=int((distance == 0).sum())))
        print(rt, count, changed, round(time.monotonic()-start, 2), flush=True)
    s.write_rows(root/"frequency.csv", results)
    s.write_rows(root/"intervention.csv", changes)
    s.paths.write_once(root/"complete.json", dict(protocol=s.json_hash(settings), spectra=s.sha(root/"frequency.csv"),
                       differences=s.sha(root/"intervention.csv"), rows=len(results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    main(s.read(s.paths.ROOT/p.parse_args().plan))
