"""Paired image baselines with equal post-edit displacements and with no DDIM iteration."""
from collections import defaultdict
import time

import numpy as np
import torch

from common import DOC, OUT, begin, fetch, json_hash, load, paths, read, read_csv, save, sha, tr, valid, write_rows
import transfer as tf
from transfer_report import interval
from advpur.research.diffpure.reference_mechanism import decision as dec, matching

CONDITIONS = ("raw", "first", "ddim", "edit_raw", "edit_first", "edit_ddim", "equal_full",
              "equal_common", "equal_projected")
METRICS = ("resnet", "mobile", "cosine", "rmse", "ssim", "bright_iou", "edge_cos", "from_start")


def summarize(items):
    groups = defaultdict(list)
    for r in items:
        groups[r["route"], r["method"]].append(r)
    scores, pairs = [], []
    for rt in tf.ROUTES:
        group = groups[rt, "ddim"]
        ids = [r["sample"] for r in group]
        labels = np.array([r["label"] for r in group])
        assert len(set(ids)) == 200 and np.all(np.bincount(labels) == 20)
        rng = np.random.default_rng(20261225)
        ix = np.hstack([rng.choice(np.flatnonzero(labels == c), size=(10000, 20)) for c in range(10)])
        metrics = {}
        for mode in CONDITIONS:
            rows = groups[rt, mode]
            assert [r["sample"] for r in rows] == ids
            row = dict(route=rt, method=mode, n=len(ids))
            for metric in METRICS:
                v = np.array([r[metric] for r in rows])
                if metric in ("resnet", "mobile"):
                    v = (v == labels).astype(float)*100
                metrics[mode, metric] = v
                row[metric] = round(float(v.mean()), 7)
            scores.append(row)
        for left, right in (("equal_full", "equal_common"), ("equal_full", "equal_projected"),
                            ("edit_raw", "raw"), ("edit_first", "first"), ("edit_ddim", "ddim"),
                            ("edit_ddim", "edit_first"), ("edit_ddim", "edit_raw")):
            for metric in METRICS:
                d = metrics[left, metric]-metrics[right, metric]
                delta, lo, hi = interval(d, ix)
                pairs.append(dict(route=rt, method=left, baseline=right, metric=metric,
                                  delta=delta, lo=lo, hi=hi, n=len(ids)))
    return scores, pairs


@torch.no_grad()
def main():
    spec = begin("cpu")
    net, mobile, cohort, prior = tf.readers(spec, "cpu")
    basis = dec.decision_basis(net.backbone.fc.weight)
    mean = fetch(spec, "train", "clean")["deep"][:, 0].mean(0)
    previous = read(DOC/"decision_image.json")
    assert previous["transfer"] == json_hash(read(tf.DEST/"protocol.json"))
    assert previous["reference"] == sha(tf.__file__) and previous["code"] == sha(dec.__file__)
    meta = dict(parent=previous, script=sha(__file__), matching=sha(matching.__file__), edit=sha(tf.layer_guidance.__file__),
                metrics=sha(tf.im.__file__), conditions=list(CONDITIONS))
    paths.write_once(DOC/"matched_images.json", meta)
    archive = {(r["sample"], r["route"]): r for r in read_csv(DOC/"decision_image_items.csv")
               if r["method"] == "full"}
    start, rows = time.monotonic(), []
    for j in range(0, 200, 10):
        path, key = OUT/"matched_images"/f"{j:04d}.pt", [json_hash(meta), j]
        if not valid(path, key):
            base = load(tf.ROOT/"base"/f"{j:04d}.pt", [previous["transfer"], "base", j])
            batch = tf.inputs(cohort, j)
            clean = batch["views"]["clean"]["x"]
            teacher = tr.responses(net, clean)[1]
            group = []
            for rt in tf.ROUTES:
                h = base["targets"][rt][0]
                view = batch["views"][rt]
                initial = dict(raw=view["x"], first=base["images"][rt], ddim=view["z"])
                targets = dict(full=h, common=dec.replace_residual(h, basis, mean), projected=dec.projected(h, basis))
                def refine(x, v):
                    return tf.layer_guidance.refine(net, x, v, h.new_ones(len(h)), steps=4, strength=1.5)
                out = {k: refine(view["z"], t) for k, t in targets.items()}
                equal = matching.equal_displacements(view["z"], out)
                norm = lambda x: (x-view["z"]).flatten(1).square().mean(1).sqrt()*255
                for image in equal.values():
                    torch.testing.assert_close(norm(image), norm(equal["full"]), atol=1e-5, rtol=1e-5)
                outputs = dict(**initial, edit_raw=refine(initial["raw"], h), edit_first=refine(initial["first"], h),
                               edit_ddim=out["full"], **{"equal_"+k: v for k, v in equal.items()})
                for name, image in outputs.items():
                    target = targets[name[6:]] if name.startswith("equal_") else h
                    values = tf.rows(net, mobile, batch, rt, name, image, [target], clean, view["z"], teacher, prior)
                    before = initial["ddim" if name.startswith("equal_") else name.removeprefix("edit_")]
                    diffs = (image-before).flatten(1).square().mean(1).sqrt()*255
                    for r, diff in zip(values, diffs):
                        r["from_start"] = float(diff)
                        if name == "edit_ddim":
                            prior_row = archive[r["sample"], rt]
                            assert all(r[k] == int(prior_row[k]) for k in ("resnet", "mobile"))
                    group.extend(values)
            save(path, group, key)
            if j % 50 == 0:
                print(j+10, round(time.monotonic()-start, 1), flush=True)
        rows.extend(load(path, key))
    scores, paired = summarize(rows)
    write_rows(DOC/"matched_images_items.csv", rows)
    write_rows(DOC/"matched_images.csv", scores)
    write_rows(DOC/"matched_images_paired.csv", paired)
    for r in scores:
        if r["route"] == "res8_pgd":
            print(r, flush=True)


if __name__ == "__main__":
    main()
