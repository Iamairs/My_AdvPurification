"""What image changes under fixed guidance? Use all paired cases, not just the successes."""
from collections import defaultdict
import time

import numpy as np
import torch

from common import DOC, OUT, begin, json_hash, load, paths, read, read_csv, save, sha, tr, valid, write_rows
import transfer as tf
from transfer_report import interval
from advpur.research.diffpure.reference_mechanism import matching, spectral as sp

MODES = ("ddim", "ramp", "low", "high", "equal_low", "equal_high")


def summarize(items):
    groups = defaultdict(list)
    for r in items:
        groups[r["route"], r["mode"]].append(r)
    scores, distances, transitions = [], [], []
    for rt in tf.ROUTES:
        base = groups[rt, "ddim"]
        ids = [r["sample"] for r in base]
        labels = np.array([r["label"] for r in base])
        assert len(set(ids)) == 200 and np.all(np.bincount(labels) == 20)
        rng = np.random.default_rng(20261225)
        ix = np.hstack([rng.choice(np.flatnonzero(labels == c), size=(10000, 20)) for c in range(10)])
        def field(mode, key):
            group = groups[rt, mode]
            assert [r["sample"] for r in group] == ids
            v = np.array([r[key] for r in group])
            if key in ("resnet", "mobile"):
                v = (v == labels).astype(float)*100
            return v
        for mode in MODES:
            metrics = {k: round(float(field(mode, k).mean()), 7)
                       for k in base[0] if k not in ("sample", "mode", "label", "route")}
            scores.append(dict(route=rt, mode=mode, n=len(base), **metrics))
        for mode, other in (("ramp", "ddim"), ("low", "ddim"), ("high", "ddim"),
                            ("high", "low"), ("equal_high", "equal_low")):
            for k in ("resnet", "mobile", "cos_resnet", "cos_mobile", "rmse", "ssim",
                      "bright_iou", "edge_cos", "distance_to_clean_end", "paired_rms"):
                delta, lo, hi = interval(field(mode, k)-field(other, k), ix)
                distances.append(dict(route=rt, mode=mode, baseline=other, metric=k, n=len(base),
                                      delta=delta, lo=lo, hi=hi))
        for reader in ("resnet", "mobile"):
            before, after = [field(m, reader) > 0 for m in ("ddim", "ramp")]
            for tag, mask in (("rescued", ~before & after), ("lost", before & ~after),
                              ("always", before & after), ("never", ~before & ~after)):
                if not mask.any():
                    continue
                metrics = {}
                for k, sign in (("rmse", -1), ("ssim", 1), ("edge_cos", 1), ("bright_iou", 1),
                                ("paired_rms", -1), ("cos_resnet", 1), ("cos_mobile", 1)):
                    changed = (field("ramp", k)-field("ddim", k))[mask]
                    metrics[k+"_mean"] = round(float(changed.mean()), 7)
                    metrics[k+"_improved"] = int((changed*sign > 0).sum())
                transitions.append(dict(route=rt, reader=reader, group=tag, n=int(mask.sum()), **metrics))
    write_rows(DOC/"pixel_scores.csv", scores)
    write_rows(DOC/"pixel_paired.csv", distances)
    write_rows(DOC/"pixel_transitions.csv", transitions)


def variants(z, final):
    low, high = sp.split_edit(final-z)
    torch.testing.assert_close((low*high).flatten(1).mean(1), z.new_zeros(len(z)), atol=1e-10, rtol=0)
    pieces = {"low": (z+low).clamp(0, 1), "high": (z+high).clamp(0, 1)}
    equal = matching.equal_displacements(z, pieces)
    torch.testing.assert_close(sp.size(equal["low"]-z), sp.size(equal["high"]-z), atol=1e-5, rtol=1e-5)
    return dict(ddim=z, ramp=final, **pieces, **{"equal_"+k: v for k, v in equal.items()})


@torch.no_grad()
def main():
    spec = begin("cpu")
    net, mobile, cohort, _ = tf.readers(spec, "cpu")
    mobile_features = torch.nn.Sequential(mobile[0], mobile[1][:-1]).eval()
    protocol = read(tf.DEST/"protocol.json")
    assert protocol["data"] == json_hash(cohort) and sha(tf.__file__) == protocol["script"]
    prior = {(r["sample"], r["route"], r["method"]): r
             for name in ("base", "ramp") for r in read_csv(tf.DEST/f"{name}.csv")}
    meta = dict(parent=json_hash(protocol), script=sha(__file__), code=sha(sp.__file__), edit=sha(matching.__file__),
                metrics=sha(tf.im.__file__), cutoff=1/8, modes=list(MODES), device="cpu")
    paths.write_once(DOC/"pixel.json", meta)
    start, output = time.monotonic(), []
    for j in range(0, 200, 10):
        path, key = OUT/"pixel"/f"{j:04d}.pt", [json_hash(meta), j]
        if not valid(path, key):
            images = load(tf.ROOT/"ramp"/f"{j:04d}.pt", [meta["parent"], "ramp", j])["images"]
            batch = tf.inputs(cohort, j)
            clean = batch["views"]["clean"]["x"]
            clean_end = batch["views"]["clean"]["z"]
            clean_features = (tr.responses(net, clean)[1], mobile_features(clean))
            paired = variants(clean_end, images["clean"])
            block = []
            for rt in tf.ROUTES:
                z = batch["views"][rt]["z"]
                delta = images[rt]-z
                low = sp.split_edit(delta)[0]
                ratio = sp.size(low).square()/sp.size(delta).square().clamp_min(1e-12)
                for name, result in variants(z, images[rt]).items():
                    r, m = tr.responses(net, result)[1], mobile_features(result)
                    stats = dict(resnet=net.backbone.fc(r).argmax(1), mobile=mobile[1][-1](m).argmax(1),
                                 **tf.im.measures(result, clean), cos_resnet=sp.cosine(r, clean_features[0]),
                                 cos_mobile=sp.cosine(m, clean_features[1]), displacement=sp.size(result-z),
                                 distance_to_clean_end=sp.size(result-clean_end), paired_rms=sp.size(result-paired[name]),
                                 low_energy_fraction=ratio)
                    for tag, target in (("original", clean), ("endpoint", clean_end)):
                        stats.update({tag+"_"+k: v for k, v in sp.toward(z, result, target).items()})
                    assert all(torch.isfinite(v).all() for v in stats.values())
                    cols = {k: v.tolist() for k, v in stats.items()}
                    for i, sid in enumerate(batch["ids"]):
                        row = dict(sample=sid, label=int(batch["labels"][i]), route=rt, mode=name,
                                   **{k: v[i] for k, v in cols.items()})
                        if name in ("ddim", "ramp"):
                            old = prior[sid, rt, name]
                            for tag in ("resnet", "mobile"):
                                if row[tag] != int(old[tag]):
                                    raise ValueError(f"Different {tag} baseline at {name}, {rt}, {sid}")
                        block.append(row)
            save(path, block, key)
            if j % 50 == 0:
                print(j+10, round(time.monotonic()-start, 1), flush=True)
        output.extend(load(path, key))
    write_rows(DOC/"pixel_items.csv", output)
    summarize(output)


if __name__ == "__main__":
    main()
