"""Audit ten local image corrections with a shared first reference and no reverse generation."""
import time

import torch
from torch.nn import functional as F

from common import DOC, OUT, begin, json_hash, load, paths, read, read_csv, save, sha, tr, valid, write_rows
import condition_images as ci
import position_features as obs
from advpur.research.diffpure.reference_mechanism import spectral

ROOT = OUT/"local_images"
PLANS = dict(raw_06=("raw", .6), raw_15=("raw", 1.5), raw_30=("raw", 3.), end_06=("ddim", .6))
NAME = "mlp_4_2501"


def ranks(points, gallery, ix, labels):
    sim = F.normalize(points, dim=1)@F.normalize(gallery, dim=1).T
    own = sim[torch.arange(len(ix)), ix]
    others = (labels[None, :] == labels[ix, None]) & (torch.arange(len(labels))[None, :] != ix[:, None])
    if not torch.all(others.sum(1) == 19):
        raise ValueError("Expected 19 other examples with the same label")
    rank = 1+((sim >= own[:, None]) & others).sum(1)
    return own, rank


@torch.no_grad()
def main():
    spec = begin()
    net, mobile, cohort, _ = ci.tf.readers(spec, "cpu")
    reader = ci.ex.restore(spec, NAME)
    other = torch.nn.Sequential(mobile[0], mobile[1][:-1]).eval()
    pos = read(DOC/"position_features.json")
    old = read(DOC/"condition_images.json")
    assert old["references"][NAME] == json_hash(read(DOC/f"export_{NAME}.json"))
    assert pos["transfer"] == json_hash(cohort) and pos["script"] == sha(obs.__file__)
    assert old["script"] == sha(ci.__file__)
    previous = {(r["sample"], r["route"]): r for r in read_csv(DOC/"condition_images_items.csv")
                if r["method"] == NAME}
    meta = dict(parent=json_hash(old), position=json_hash(pos), script=sha(__file__), reader=NAME,
                edit=sha(ci.tf.layer_guidance.__file__), image=sha(ci.tf.im.__file__), steps=10, device="cpu",
                plans={k: list(v) for k, v in PLANS.items()}, torch=str(torch.__version__))
    paths.write_once(DOC/"local_images.json", meta)
    start, output = time.monotonic(), []
    batches = [ci.tf.inputs(cohort, j) for j in range(0, 200, 10)]
    labels = torch.tensor([int(k) for b in batches for k in b["labels"]])
    clean = [b["views"]["clean"]["x"] for b in batches]
    gallery_r = torch.cat([tr.responses(net, x)[1] for x in clean])
    gallery_m = torch.cat([other(x) for x in clean])
    targets = {rt: reader(load(*obs.key(pos, "transfer", 100, 180, f"{rt}_0_0"))) for rt in ci.tf.ROUTES}
    for b, data in enumerate(batches):
        j = b*10
        path, key = ROOT/f"{j:04d}.pt", [json_hash(meta), j]
        if not valid(path, key):
            layer = load(ci.ROOT/NAME/f"{j:04d}.pt", [json_hash(old), NAME, j])
            block, images = [], {}
            ix = torch.arange(j, j+10)
            for rt in ci.tf.ROUTES:
                view, target = data["views"][rt], targets[rt][ix]
                source = dict(raw=view["x"], ddim=view["z"], generated=layer["images"][rt])
                for name, (start_at, strength) in PLANS.items():
                    source[name] = ci.tf.layer_guidance.refine(net, source[start_at], target,
                                                               target.new_ones(len(target)), steps=10, strength=strength)
                images[rt] = {k: v for k, v in source.items() if k in PLANS}
                for name, z in source.items():
                    a = tr.responses(net, z)[1]
                    m = other(z)
                    cos_r, rank_r = ranks(a, gallery_r, ix, labels)
                    cos_m, rank_m = ranks(m, gallery_m, ix, labels)
                    stats = dict(**ci.tf.im.measures(z, clean[b]), change=spectral.size(z-view["x"]),
                                 linf=(z-view["x"]).abs().flatten(1).amax(1)*255,
                                 resnet=net.backbone.fc(a).argmax(1), mobile=mobile[1][-1](m).argmax(1),
                                 reference=net.backbone.fc(target).argmax(1), cos_resnet=cos_r, cos_mobile=cos_m,
                                 rank_resnet=rank_r, rank_mobile=rank_m)
                    if not all(torch.isfinite(v).all() for v in stats.values()) or z.min() < 0 or z.max() > 1:
                        raise ValueError("Invalid image measurement")
                    cols = {k: v.tolist() for k, v in stats.items()}
                    for i, sid in enumerate(data["ids"]):
                        block.append(dict(route=rt, method=name, sample=sid, label=int(labels[i+j]),
                                          **{k: v[i] for k, v in cols.items()}))
            save(path, dict(rows=block, images=images), key)
            if j % 20 == 0:
                print(j+10, round(time.monotonic()-start, 1), flush=True)
        output.extend(load(path, key)["rows"])
    cross = []
    for k in ("reference", "resnet", "mobile"):
        changed = sum(r[k] != int(previous[r["sample"], r["route"]][k]) for r in output if r["method"] == "generated")
        if changed > 2:
            raise ValueError(f"Device transfer changed {changed} classifications for {k}")
        cross.append(dict(column=k, n=1000, changes=changed))
    write_rows(DOC/"local_images_cross.csv", cross)
    write_rows(DOC/"local_images_items.csv", output)


if __name__ == "__main__":
    main()
