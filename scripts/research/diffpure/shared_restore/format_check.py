"""What remains after exporting the restored grayscale image to eight bits? No further purification."""
import argparse
import time

import torch

import study as s
import panels
import replay
import frozen
import benchmark
import fast_measure
import representation as rep
import reference_masks
from advpur.research.diffpure.shared_restore import structure

ROOT = s.ROOT/"format_check"
DEST = s.DOC/"format_check"


def export(image):
    if image.is_floating_point():
        return (image.clamp(0, 1)*255).round().to(torch.uint8).float()/255
    raise TypeError("Expected floating-point image")


def mapping(plan):
    requested = {"foundation": ["raw", "pair", "agree", "balanced"]}
    for entry in plan["models"]:
        keep = [k for k in entry["methods"] if k in plan["secondary"]]
        if keep:
            requested[entry["group"]] = keep
    return requested


@torch.no_grad()
def main(spec, plan, device):
    dest = DEST/plan["tag"]
    inputs = panels.pack()
    ids, y = inputs["ids"], inputs["y"]
    labels = y.to(device)
    groups = mapping(plan)
    meta = {g: frozen.metadata(g) for g in groups}
    info = dict(plan=s.json_hash(plan), methods=groups, inputs={k: s.json_hash(m) for k, m in meta.items()},
                interval="round(255*image)/255", n=len(y), routes=list(panels.VIEWS),
                code=s.signatures(__file__, fast_measure.__file__, rep.__file__, benchmark.__file__))
    s.paths.write_once(dest/"protocol.json", info)
    support = reference_masks.get(spec, "test", ids)
    nets = {k: panels.network(spec, k, device) for k in rep.NAMES}
    banks = rep.gallery(device)
    score = replay.ExactReplay(lambda *args: rep.evaluate(nets, banks, *args), s.BS)
    measure = fast_measure.FixedMeasures(device)
    saved, start = {}, time.monotonic()
    for rt in panels.VIEWS:
        rows = []
        for j in range(0, len(y), s.BS):
            path, key = ROOT/plan["tag"]/rt/f"{j:04d}.pt", [s.json_hash(info), rt, j]
            if not s.valid(path, key):
                sl = slice(j, j+s.BS)
                index = torch.arange(j, j+len(ids[sl]), device=device)
                observed, clean = [inputs["views"][a][sl].to(device) for a in (rt, "clean")]
                area = support[sl].to(device)
                dark = structure.masks(clean, area)
                target, mask = rep.matches(labels, index)
                parts = {}
                for group, methods in groups.items():
                    data = frozen.batch(meta[group], rt, j)
                    if data["ids"] != ids[sl]:
                        raise ValueError("Mismatched query set")
                    for name in methods:
                        continuous = data["pixels"][name].to(device)
                        image = export(continuous)
                        if j == 0:
                            torch.testing.assert_close(image, export(image), rtol=0, atol=0)
                        values = measure(image, clean, observed, area, dark)
                        reads = score(image, target, index, mask)
                        parts[name] = dict(**values, linf=(image-observed).abs().flatten(1).amax(1)*255,
                                           **reads, rounding=structure.spread(continuous-image))
                scores = torch.stack([fast_measure.pack(rec) for rec in parts.values()]).cpu()
                result = []
                for (method, columns), matrix in zip(parts.items(), scores):
                    result.extend(benchmark.to_records(rt, method, ids[sl], y[sl], columns, matrix))
                s.save(path, result, key)
            rows.extend(s.load(path, key))
        s.write_rows(dest/(rt+".csv"), rows)
        saved[rt] = s.sha(dest/(rt+".csv"))
        print(rt, len(rows), round(time.monotonic()-start, 1), flush=True)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), hashes=saved))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("plan")
    args = p.parse_args()
    main(s.setup(args.device), s.read(s.paths.ROOT/args.plan), args.device)
