"""Evaluate already-frozen image archives. The networks and clean features here are never used to purify."""
import argparse
import time

import torch

import study as s
import panels
import reference_masks
import representation as rep
import replay
from advpur.research.diffpure.shared_restore import structure

ROOT = s.ROOT/"benchmark"
DEST = s.DOC/"benchmark"


def config(spec, images):
    return dict(inputs=s.json_hash(images), panel=s.json_hash(s.read(panels.DEST/"protocol.json")),
                masks=s.json_hash(reference_masks.tag(spec, "test")),
                gallery=s.json_hash(s.read(rep.DEST/"complete.json")), readers=list(rep.NAMES),
                code=s.signatures(__file__, structure.__file__, structure.im.__file__, rep.__file__, replay.__file__),
                metrics="same-image similarity; within-class rank with ties counted against the query")


def measure(nets, banks, img, labels, index, clean, x, masks, *, evaluate=None, matched=None):
    if (img.shape != x.shape or clean.shape != x.shape or not torch.isfinite(img).all()
            or img.min() < 0 or img.max() > 1):
        raise ValueError("Invalid input to reader")
    fidelity = structure.evaluate(img, clean, x, *masks)
    scores = (rep.metrics(nets, banks, img, labels, index) if evaluate is None else
              evaluate(img, matched[0], index, matched[1]))
    return dict(**fidelity, linf=(img-x).abs().flatten(1).amax(1)*255, **scores)


def to_records(route, method, ids, y, metrics):
    if not torch.isfinite(torch.stack(list(metrics.values()))).all():
        raise ValueError("Nonfinite score")
    vals = {k: ([round(v, 7) for v in column.tolist()] if column.is_floating_point() else column.tolist())
            for k, column in metrics.items()}
    return [dict(sample=sid, label=int(y[i]), route=route, method=method, **{k: row[i] for k, row in vals.items()})
            for i, sid in enumerate(ids)]


def validate_replay(data, rows):
    reference = {}
    check = {"raw": "raw", "ddim": "shared_ddim", "pair": "shared_pair"}
    for r in s.read_csv(s.DOC/"baseline/items.csv"):
        if r["method"] in check.values():
            reference[r["route"], r["sample"], r["method"]] = int(r["res"]), int(r["mob"])
    counts = 0
    for r in rows:
        key = check.get(r["method"])
        if key and (r["route"], r["sample"], key) in reference:
            if (r["res"], r["mob"]) != reference[r["route"], r["sample"], key]:
                raise ValueError("Different primary predictions")
            counts += 1
        if key == "raw" and r["route"] == "clean":
            for name in rep.NAMES:
                if abs(r[name+"_cos"]-1) > 5e-5:
                    raise ValueError("Clean feature mismatch")
    if len(set(r["sample"] for r in rows)) != len(data["ids"]):
        raise ValueError("Test cohort does not match")
    return counts


@torch.no_grad()
def main(group, device):
    import frozen
    spec = s.setup(device)
    data = panels.pack()
    ids = data["ids"]
    meta = frozen.metadata(group)
    if (meta["ids"] != s.json_hash(ids) or meta["panel"] != s.json_hash(s.read(panels.DEST/"protocol.json"))
            or len(ids) != 2425):
        raise ValueError("Image set does not match the panel")
    protocol = config(spec, meta)
    dest = DEST/group
    s.paths.write_once(dest/"protocol.json", protocol)
    banks = rep.gallery(device)
    nets = {k: panels.network(spec, k, device) for k in rep.NAMES}
    evaluate = replay.ExactReplay(lambda *args: rep.evaluate(nets, banks, *args), s.BS)
    support = reference_masks.get(spec, "test", ids)
    labels = data["y"].to(device)
    start, replay = time.monotonic(), {}
    for route in meta["routes"]:
        output = []
        for j in range(0, len(ids), s.BS):
            sl = slice(j, j+s.BS)
            path, key = ROOT/group/route/f"{j:04d}.pt", [s.json_hash(protocol), route, j]
            if not s.valid(path, key):
                images = frozen.batch(meta, route, j)
                if images["ids"] != ids[sl] or list(images["pixels"]) != meta["methods"]:
                    raise ValueError("Changed images")
                clean, observed = (data["views"][r][sl].to(device) for r in ("clean", route))
                area = support[sl].to(device)
                masks = area, structure.masks(clean, area)
                index = torch.arange(j, j+len(observed), device=device)
                matched = rep.matches(labels, index)
                partial = []
                for method, img in images["pixels"].items():
                    stats = measure(nets, banks, img.to(device), labels, index, clean, observed, masks,
                                    evaluate=evaluate, matched=matched)
                    partial.extend(to_records(route, method, ids[sl], data["y"][sl], stats))
                s.save(path, partial, key)
            output.extend(s.load(path, key))
        if len(output) != len(ids)*len(meta["methods"]):
            raise ValueError("Mismatched row count")
        replay[route] = validate_replay(data, output)
        s.write_rows(dest/(route+".csv"), output)
        print(group, route, len(output), replay[route], round(time.monotonic()-start, 1),
              s.gpu_memory(device), flush=True)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(protocol), replayed=replay,
                        n=len(ids), methods=meta["methods"], routes=meta["routes"],
                        hashes={rt: s.sha(dest/(rt+".csv")) for rt in meta["routes"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device")
    p.add_argument("groups", nargs="+")
    args = p.parse_args()
    for name in args.groups:
        main(name, args.device)
