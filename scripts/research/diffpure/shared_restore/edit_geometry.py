"""Resolve changes in squared pixel error into equal-length and length-dependent terms. Offline only."""
import numpy as np

import alignment
import amplitude_table as amp
import cross_reader as cross
import study as s
import tables


FOLDER = s.DOC/"edit_geometry"
ORIGIN = "shift_equivariant"


def geometry(raw, z):
    """Distances in grayscale units define the per-image projection onto the proposed edit direction."""
    radius, residual, step = raw["rmse"], z["rmse"], z["displacement"]
    dot, cos, ok = alignment.geometry(raw, z)
    projection = np.divide(dot, step, out=np.zeros_like(dot), where=step > 1e-8)
    if np.any(np.abs(projection) > radius+1e-3) or np.any(step < 0):
        raise ValueError("Invalid projected distance")
    gain = radius*radius-residual*residual
    np.testing.assert_allclose(gain, step*(2*projection-step), atol=1e-4, rtol=0)
    return dict(length=step, projection=projection, cosine=cos, defined=ok, gain=gain)


def compare(raw, left, right):
    """Symmetric two-order decomposition of B-to-A MSE gains. Also report comparison at common shorter RMS."""
    a, b = [geometry(raw, z) for z in (left, right)]
    ra, rb = a["length"], b["length"]
    pa, pb = a["projection"], b["projection"]
    direction = (pa-pb)*(ra+rb)
    size = (ra-rb)*(pa+pb-ra-rb)
    net = a["gain"]-b["gain"]
    np.testing.assert_allclose(net, direction+size, rtol=0, atol=2e-4)
    shorter = np.minimum(ra, rb)
    same = 2*shorter*(pa-pb)
    if np.any((ra <= 1e-8) | (rb <= 1e-8)):
        raise ValueError("Do not decompose the direction of zero edits")
    return dict(gain_a=a["gain"], gain_b=b["gain"], net=net, direction=direction, length_effect=size,
                shorter_gain=same, length_a=ra, length_b=rb, projection_a=pa, projection_b=pb,
                closer_a=(a["gain"] > 0)*100., closer_b=(b["gain"] > 0)*100.)


def pairs(level):
    out = [(k, ORIGIN) for k in amp.METHODS if k != ORIGIN]
    if level == 8:
        out.extend([(ORIGIN, "iso_low"), ("shift_circular", "iso_low"), ("shift_shifted", "iso_low"),
                    ("shift_predict", ORIGIN), ("integrated", "pixel")])
    return out


def main():
    spec = amp.run.plan()
    if (spec != s.read(amp.run.REGISTERED) or
            s.read(amp.DEST/"verified.json")["plan"] != s.json_hash(spec)):
        raise ValueError("Changed strength setup")
    groups = ["foundation", "selected", "reconstruct", "iso_low", "shift_circular", "shift_shifted",
              "shift_predict", *amp.METHODS]
    ids, full = cross.resolve(groups)
    half, _ = amp.half_tables(spec, ids)
    y = np.array([label for _, label in ids])
    weights = tables.paired_weights(y)
    summary, tags, columns = [], [], []
    for level, dataset in ((8, full), (4, half)):
        for attack in cross.ATTACKS:
            for a, b in pairs(level):
                saved = {}
                for reader in cross.NAMES:
                    key = f"{reader}{level}_{attack}"
                    raw = dataset[key, "raw"]
                    saved[reader] = compare(raw, dataset[key, a], dataset[key, b])
                averaged = {k: np.mean([saved[v][k] for v in cross.OTHERS], axis=0) for k in saved["res"]}
                saved["external"] = averaged
                for reader, values in saved.items():
                    tag = dict(level=level, attack=attack, method=a, baseline=b, reader=reader, n=len(y))
                    summary.append(dict(**tag, **{k: round(float(v.mean()), 8) for k, v in values.items()}))
                    for metric in ("net", "direction", "length_effect", "shorter_gain"):
                        tags.append(dict(**tag, metric=metric))
                        columns.append(values[metric])
    contrasts = []
    for j in range(0, len(tags), 100):
        contrasts.extend(tables.effects(tags[j:j+100], columns[j:j+100], weights))
    tables.write(FOLDER/"overview.csv", summary)
    tables.write(FOLDER/"paired.csv", contrasts)
    print("verified image geometry", len(summary), len(contrasts))


if __name__ == "__main__":
    main()
