"""Paired schedule direction tests after shrinking the two edits to equal actual output RMS."""
import numpy as np
import torch

from common import DOC, begin, json_hash, load, paths, read, sha, tr, write_rows
import transfer as tf
from transfer_report import interval
from advpur.research.diffpure.reference_mechanism import matching, spectral as sp

PAIRS = (("ramp", "flat"), ("ramp", "late"), ("ramp_matched", "flat"))


def schedule_table(meta):
    rows = []
    for plan, weights in meta["levels"].items():
        if plan == "endpoint":
            continue
        direct = [c*d for c, d in zip(weights, meta["transfer"])]
        rows.append(dict(method=plan, nonzero=sum(w > 0 for w in weights), total=sum(weights),
                         weighted=sum(direct), last_five=sum(direct[-5:]), last_step=direct[-1]))
    write_rows(DOC/"schedules.csv", rows)


@torch.no_grad()
def main():
    spec = begin("cpu")
    net, mobile, cohort, _ = tf.readers(spec, "cpu")
    meta = read(tf.DEST/"protocol.json")
    assert meta["data"] == json_hash(cohort) and sha(tf.__file__) == meta["script"]
    schedule_table(meta)
    info = dict(transfer=json_hash(meta), pairs=[list(p) for p in PAIRS], code=sha(matching.__file__),
                script=sha(__file__), spectral=sha(sp.__file__), device="cpu")
    paths.write_once(DOC/"schedule_match.json", info)
    all_rows = []
    for j in range(0, 200, 10):
        batch = tf.inputs(cohort, j)
        clean = batch["views"]["clean"]["x"]
        teacher = tr.responses(net, clean)[1]
        images = {name: load(tf.ROOT/name/f"{j:04d}.pt", [json_hash(meta), name, j])["images"]
                  for name in sorted(set(k for pair in PAIRS for k in pair))}
        for rt in tf.ROUTES:
            z = batch["views"][rt]["z"]
            for primary, other in PAIRS:
                equal = matching.equal_displacements(z, {k: images[k][rt] for k in (primary, other)})
                torch.testing.assert_close(sp.size(equal[primary]-z), sp.size(equal[other]-z), atol=1e-5, rtol=1e-5)
                for mode, image in equal.items():
                    h = tr.responses(net, image)[1]
                    stats = dict(resnet=net.backbone.fc(h).argmax(1), mobile=mobile(image).argmax(1),
                                 **tf.im.measures(image, clean), cosine=sp.cosine(h, teacher),
                                 rms=sp.size(image-z), natural=sp.size(images[mode][rt]-z))
                    values = {k: v.tolist() for k, v in stats.items()}
                    for i, sid in enumerate(batch["ids"]):
                        all_rows.append(dict(sample=sid, label=int(batch["labels"][i]), route=rt,
                                             primary=primary, reference=other, mode=mode,
                                             **{k: v[i] for k, v in values.items()}))
        if j % 50 == 0:
            print(j+10, flush=True)
    write_rows(DOC/"schedule_match_items.csv", all_rows)
    deltas = []
    for rt in tf.ROUTES:
        for a, b in PAIRS:
            group = [r for r in all_rows if (r["route"], r["primary"], r["reference"]) == (rt, a, b)]
            rows = {m: [r for r in group if r["mode"] == m] for m in (a, b)}
            labels = np.array([r["label"] for r in rows[a]])
            assert all([r["sample"] for r in rows[m]] == cohort["ids"] for m in (a, b))
            rng = np.random.default_rng(20261225)
            ix = np.hstack([rng.choice(np.flatnonzero(labels == c), size=(10000, 20)) for c in range(10)])
            for key in ("resnet", "mobile", "rms", "natural", "cosine", "rmse", "ssim", "bright_iou", "edge_cos"):
                def read_values(mode):
                    v = np.array([r[key] for r in rows[mode]])
                    return (v == labels).astype(float)*100 if key in ("resnet", "mobile") else v
                left, right = read_values(a), read_values(b)
                diff, lo, hi = interval(left-right, ix)
                deltas.append(dict(route=rt, primary=a, reference=b, n=len(labels), metric=key,
                                   left=round(float(left.mean()), 6), right=round(float(right.mean()), 6),
                                   delta=diff, lo=lo, hi=hi))
    write_rows(DOC/"schedule_match.csv", deltas)


if __name__ == "__main__":
    main()
