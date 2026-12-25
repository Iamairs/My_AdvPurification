"""Paired endpoint intervention on decision-equivalent references. Uses stored DDIM only."""
import time

import numpy as np
import torch

from common import DOC, OUT, begin, fetch, json_hash, load, paths, read, save, sha, tr, valid, write_rows
import transfer as tf
from transfer_report import interval
from advpur.research.diffpure.reference_mechanism import decision as dec


def summarize(rows):
    results = []
    for rt in tf.ROUTES:
        subset = {mode: [r for r in rows if r["route"] == rt and r["method"] == mode]
                  for mode in ("full", "common", "projected")}
        ids = [r["sample"] for r in subset["full"]]
        labels = np.array([r["label"] for r in subset["full"]])
        assert len(set(ids)) == 200 and np.all(np.bincount(labels) == 20)
        rng = np.random.default_rng(20261225)
        ix = np.hstack([rng.choice(np.flatnonzero(labels == c), size=(10000, 20)) for c in range(10)])
        for metric in ("resnet", "mobile", "cosine", "rmse", "ssim", "bright_iou", "edge_cos", "change", "vs_full"):
            def values(mode):
                assert [r["sample"] for r in subset[mode]] == ids
                v = np.array([r[metric] for r in subset[mode]])
                return (v == labels).astype(float)*100 if metric in ("resnet", "mobile") else v
            left = values("full")
            for mode in ("common", "projected"):
                right = values(mode)
                diff, lo, hi = interval(left-right, ix)
                results.append(dict(route=rt, baseline=mode, n=len(ids), metric=metric,
                                    full=round(float(left.mean()), 7), other=round(float(right.mean()), 7),
                                    delta=diff, lo=lo, hi=hi))
    return results


@torch.no_grad()
def main():
    spec = begin("cpu")
    net, mobile, cohort, prior = tf.readers(spec, "cpu")
    head = net.backbone.fc
    basis = dec.decision_basis(head.weight)
    mean = fetch(spec, "train", "clean")["deep"][:, 0].mean(0)
    protocol = read(tf.DEST/"protocol.json")
    assert protocol["data"] == json_hash(cohort) and protocol["script"] == sha(tf.__file__)
    assert protocol["metric"] == sha(tf.im.__file__) and protocol["edit"] == sha(tf.layer_guidance.__file__)
    meta = dict(transfer=json_hash(protocol), script=sha(__file__), code=sha(dec.__file__),
                reference=sha(tf.__file__), dimension=mean.numel(), rank=len(basis),
                device="cpu", torch=str(torch.__version__), steps=4, strength=1.5)
    paths.write_once(DOC/"decision_image.json", meta)
    start, rows = time.monotonic(), []
    for j in range(0, 200, 10):
        path, key = OUT/"decision_image"/f"{j:04d}.pt", [json_hash(meta), j]
        if not valid(path, key):
            base = load(tf.ROOT/"base"/f"{j:04d}.pt", [meta["transfer"], "base", j])
            batch = tf.inputs(cohort, j)
            clean = batch["views"]["clean"]["x"]
            teacher = tr.responses(net, clean)[1]
            group = []
            for rt in tf.ROUTES:
                h = base["targets"][rt][0]
                z = batch["views"][rt]["z"]
                variants = dict(full=h, common=dec.replace_residual(h, basis, mean), projected=dec.projected(h, basis))
                original = None
                for name, target in variants.items():
                    torch.testing.assert_close(dec.centered(head(target)), dec.centered(head(h)), atol=1e-4, rtol=1e-4)
                    assert torch.equal(head(target).argmax(1), head(h).argmax(1))
                    image = tf.layer_guidance.refine(net, z, target, h.new_ones(len(h)), steps=4, strength=1.5)
                    if original is None:
                        original = image
                    values = tf.rows(net, mobile, batch, rt, name, image, [target], clean, z, teacher, prior)
                    for r, diff in zip(values, (image-original).flatten(1).square().mean(1).sqrt()*255):
                        r["vs_full"] = float(diff)
                    group.extend(values)
            save(path, group, key)
            if j % 50 == 0:
                print(j+10, round(time.monotonic()-start, 1), flush=True)
        rows.extend(load(path, key))
    write_rows(DOC/"decision_image_items.csv", rows)
    stats = summarize(rows)
    write_rows(DOC/"decision_image.csv", stats)
    for r in stats:
        if r["metric"] in ("resnet", "mobile"):
            print(r, flush=True)


if __name__ == "__main__":
    main()
