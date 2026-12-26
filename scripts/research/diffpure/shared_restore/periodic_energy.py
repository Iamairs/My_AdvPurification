"""Offline orthogonal projection onto textures repeated with a given display-grid period."""
import time

import numpy as np
import torch

import frozen
import panels
import study as s
import tables


DEST = s.DOC/"periodic_energy"
PERIODS = (2, 4, 8, 16, 32)
METHODS = {"selected": "integrated", "iso_low": "iso_low", "iso_plain": "iso_plain"}


def project(x, period):
    """Mean over all pixels with the same pair of residues. Input has no DC term."""
    if x.ndim != 3 or period < 1 or x.shape[-2] % period or x.shape[-1] % period:
        raise ValueError("Expected whole periods on the grid")
    n, h, w = x.shape
    return x.reshape(n, h//period, period, w//period, period).mean((1, 3))


def expand(tile, shape):
    return np.tile(tile, (1, shape[-2]//tile.shape[1], shape[-1]//tile.shape[2]))


def center(x):
    return x-x.mean((1, 2), keepdims=True)


def norm(x):
    return (x*x).mean((1, 2))


def moments(u, v):
    return np.stack((norm(u), norm(v), (u*v).mean((1, 2))), axis=1)


def metrics(truth, edits):
    a = center(truth)
    b = center(edits)
    total = moments(a, b)
    result = []
    for period in PERIODS:
        left, right = project(a, period), project(b, period)
        part = moments(left, right)
        if np.any(part[:, :2] > total[:, :2]+1e-8):
            raise ValueError("Invalid projected energy")
        result.append(part)
    if np.min(np.diff(np.stack(result)[:, :, :2], axis=0)) < -1e-9:
        raise ValueError("Nested projections must have nondecreasing energy")
    return np.stack([total, *result], axis=1)


def describe(stats, j):
    if stats.ndim != 3 or stats.shape[1:] != (1+len(PERIODS), 3):
        raise ValueError("Check projection records")
    true_all, edit_all, _ = stats[:, 0].mean(0)
    a, b, d = stats[:, j].mean(0)
    if true_all <= 0 or edit_all <= 0:
        raise ValueError("Zero signal")
    c = d/np.sqrt(a*b) if a*b else 0.
    return dict(signal=a, correction=b, projection=d, remaining=a+b-2*d, cosine=c,
                true_fraction=a/true_all, edit_fraction=b/edit_all,
                reduction=2*d-b, relative_reduction=(2*d-b)/a if a else 0.)


@torch.no_grad()
def main():
    s.setup("cpu")
    data = panels.pack()
    meta = {g: frozen.metadata(g) for g in METHODS}
    p = s.read(panels.DEST/"protocol.json")
    ids = data["ids"]
    if (len(set(ids)) != 2425 or any(m["panel"] != s.json_hash(p) or m["ids"] != s.json_hash(ids)
            or METHODS[k] not in m["methods"] for k, m in meta.items())):
        raise ValueError("Changed paired inputs")
    info = dict(panel=s.json_hash(p), methods=METHODS, n=len(ids), periods=list(PERIODS),
                scope="posthoc, all clean images and all modified inputs, DC excluded",
                archive={k: s.read(frozen.DEST/k/"complete.json") for k in METHODS},
                code=s.signatures(__file__, frozen.__file__))
    s.paths.write_once(DEST/"protocol.json", info)
    rows, items, started = [], [], time.monotonic()
    clean = data["views"]["clean"]
    for rt, tensor in data["views"].items():
        totals = {m: [] for m in METHODS.values()}
        clean_energy = []
        changed = 0
        for j in range(0, len(ids), s.BS):
            sl = slice(j, j+s.BS)
            x, c = [v[sl, 0].numpy().astype(np.float64)*255 for v in (tensor, clean)]
            keep = np.ones(len(c), dtype=bool) if rt == "clean" else np.any(x != c, axis=(1, 2))
            if not keep.any():
                continue
            changed += int(keep.sum())
            signal = c[keep] if rt == "clean" else (c-x)[keep]
            clean_energy.append(metrics(c[keep], c[keep]))
            for group, method in METHODS.items():
                sample = frozen.batch(meta[group], rt, j)
                if sample["ids"] != ids[sl]:
                    raise ValueError("Unpaired generated images")
                z = sample["pixels"][method][:, 0].numpy().astype(np.float64)*255
                edits = (z-x)[keep]
                stat = metrics(signal, edits)
                totals[method].append(stat)
                if not j:
                    for raw in (signal, edits):
                        t = center(raw)
                        q = expand(project(t, 16), t.shape)
                        np.testing.assert_allclose(norm(t), norm(q)+norm(t-q), rtol=2e-10, atol=1e-8)
                        np.testing.assert_allclose(q, expand(project(q, 16), t.shape), rtol=0, atol=1e-9)
                k = PERIODS.index(16)+1
                for sid, v in zip(np.array(ids[sl])[keep], stat):
                    d = dict(route=rt, method=method, sample=sid)
                    for suffix, vals in (("all", v[0]), ("p16", v[k])):
                        for name, value in zip(("signal", "correction", "projection"), vals):
                            d[name+"_"+suffix] = round(float(value), 9)
                    items.append(d)
        background = np.concatenate(clean_energy)
        for method, blocks in totals.items():
            combined = np.concatenate(blocks)
            if len(combined) != changed:
                raise ValueError("Changed denominator")
            for j, period in enumerate((0, *PERIODS)):
                v = describe(combined, j)
                q = describe(background, j)
                if rt == "clean":
                    # There is no true repair direction for a clean input.
                    for k in ("remaining", "reduction", "relative_reduction"):
                        v.pop(k)
                rows.append(dict(route=rt, method=method, period=period, n=changed,
                                 clean_fraction=round(q["true_fraction"], 9),
                                 **{k: round(float(v[k]), 9) if k in v else "" for k in
                                    ("signal", "correction", "projection", "remaining", "cosine",
                                     "true_fraction", "edit_fraction", "reduction", "relative_reduction")}))
        print(rt, changed, round(time.monotonic()-started, 1), flush=True)
    tables.write(DEST/"summary.csv", rows)
    tables.write(DEST/"items.csv", items)
    s.paths.write_once(DEST/"complete.json", dict(protocol=s.json_hash(info), rows=len(items),
                       files={k: s.sha(DEST/(k+".csv")) for k in ("summary", "items")}))


if __name__ == "__main__":
    main()
