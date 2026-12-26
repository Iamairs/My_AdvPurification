"""Read the same frozen images before and after sharing the denoiser. Full precision, matched batch size."""
import sys
import time

import torch
from torch.nn import functional as F

import study as s
import panels
import collect_shared as collect
import reference_masks
from common import evaluation
from advpur.research.diffpure.shared_restore import structure, fusion

METHODS = ("raw", "native_ddim", "native_pair", "dual_single", "dual_pair",
           "shared_ddim", "shared_single", "shared_pair", "shrunk")
DEST = s.DOC/"baseline"
ROOT = s.ROOT/"baseline"
READERS = ("res", "mob")


def prior_images(archive, j, records):
    old = s.dual.original
    same = s.read(s.dual.DEST/"protocol.json")
    local = s.load(s.dual.local.ROOT/f"{j:04d}.pt", [same["local"], j])
    previous = s.load(old.ROOT/f"{j:04d}.pt", [same["previous"], j])
    dual = s.load(s.dual.ROOT/f"{j:04d}.pt", [s.json_hash(same), j])
    result = {}
    for route in s.TEST:
        mapped = s.sw.MAP.get(route)
        ref = [r for r in dual["rows"] if r["route"] == route and r["method"] == "pair2"]
        if ([r["sample"] for r in ref] != records["ids"] or [r["label"] for r in ref] != records["y"].tolist()):
            raise ValueError("Unmatched input")
        native = archive[mapped][j:j+s.BS] if mapped else local["images"][route]["ddim"]
        result[route] = dict(native_ddim=native, native_pair=previous["images"][route, "pair2"],
                             dual_single=dual["images"][route, "single"], dual_pair=dual["images"][route, "pair2"])
    return result


def display(image, clean, observed, masks):
    return structure.evaluate(image, clean, observed, *masks)


def packed_metrics(nets, image, target, clean, observed, masks):
    measures = display(image, clean, observed, masks)
    for name, net in nets.items():
        scores = net(image)
        measures[name] = scores.argmax(1)
        measures[name+"_gap"] = (scores.gather(1, target[:, None])[:, 0]
                                 -scores.masked_fill(F.one_hot(target, 10).bool(), -torch.inf).amax(1))
    if not all(torch.isfinite(v).all() for v in measures.values()):
        raise ValueError("Nonfinite measurements")
    return {k: ([round(x, 6) for x in v.tolist()] if v.is_floating_point() else v.tolist())
            for k, v in measures.items()}


def original_decisions():
    baseline = {}
    for path, lookup in ((s.PRIOR/"local_full/items.csv", dict(raw="raw", ddim="native_ddim")),
                         (s.PRIOR/"pair_endpoints/items.csv", dict(pair2="native_pair")),
                         (s.dual.DEST/"items.csv", dict(single="dual_single", pair2="dual_pair"))):
        for r in s.read_csv(path):
            if r["method"] in lookup:
                baseline[r["route"], lookup[r["method"]], r["sample"]] = (int(r["resnet"]), int(r["mobile"]))
    if len(baseline) != len(s.TEST)*2425*5:
        raise ValueError("Wrong baseline size")
    return baseline


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    data = panels.pack()
    archive = evaluation(spec)
    ids, y = data["ids"], data["y"]
    old = original_decisions()
    info = collect.metadata("test")
    if s.read(s.DOC/"shared_test_complete.json")["protocol"] != s.json_hash(info) or archive["ids"] != ids:
        raise ValueError("Incomplete run or mismatched samples")
    protocol = dict(input=s.json_hash(info), methods=list(METHODS), readers=list(READERS), n=len(ids), batch=s.BS,
                    panel=s.json_hash(s.read(panels.DEST/"protocol.json")), temperature=1.,
                    code=s.signatures(__file__, structure.__file__, reference_masks.__file__, fusion.__file__),
                    support=s.json_hash(reference_masks.tag(spec, "test")))
    s.paths.write_once(DEST/"protocol.json", protocol)
    nets = {k: panels.network(spec, k, device) for k in READERS}
    mask = reference_masks.get(spec, "test", ids)
    started, output, mismatches = time.monotonic(), [], []
    for j in range(0, len(ids), s.BS):
        sl = slice(j, j+s.BS)
        path, key = ROOT/f"{j:04d}.pt", [s.json_hash(protocol), j]
        if not s.valid(path, key):
            block = collect.batch(info, j)
            if block["ids"] != ids[sl] or not torch.equal(y[sl], block["y"]):
                raise ValueError("Different input order")
            prior = prior_images(archive, j, block)
            clean, support = data["views"]["clean"][sl].to(device), mask[sl].to(device)
            masks = support, structure.masks(clean, support)
            records = []
            for route in s.TEST:
                x = data["views"][route][sl].to(device)
                vals = block["records"][route]
                target = ((vals["vplus"]+vals["vminus"])*.5).to(device)
                scores = nets["res"].backbone.fc(target)
                references = scores.argmax(1).tolist()
                base, proposal = (vals[k].to(device) for k in ("ddim", "pair2"))
                images = dict(raw=x, **prior[route], shared_ddim=base, shared_single=vals["single"],
                              shared_pair=proposal, shrunk=fusion.shrink(base, proposal, scores))
                if tuple(images) != METHODS:
                    raise ValueError("Unexpected baseline")
                for name, v in images.items():
                    metrics = packed_metrics(nets, v.to(device), y[sl].to(device), clean, x, masks)
                    for i, sid in enumerate(block["ids"]):
                        records.append(dict(sample=sid, label=int(y[j+i]), route=route, method=name,
                                            pair_reference=references[i], **{k: row[i] for k, row in metrics.items()}))
            s.save(path, records, key)
        chunk = s.load(path, key)
        for t in chunk:
            if t["method"] in METHODS[:5]:
                a, b = old.pop((t["route"], t["method"], t["sample"]))
                if (a, b) != (t["res"], t["mob"]):
                    mismatches.append(dict(sample=t["sample"], route=t["route"], method=t["method"],
                                           res=t["res"], mob=t["mob"], old_res=a, old_mob=b))
        output.extend(chunk)
        if j % 200 == 0:
            print(j, len(ids), round(time.monotonic()-started, 1), s.gpu_memory(device), flush=True)
    if old or len(output) != 2425*len(s.TEST)*len(METHODS) or len(mismatches) > 3:
        raise ValueError(f"Unmatched results {len(old)}, {len(output)}, {len(mismatches)}")
    if mismatches:
        s.write_rows(DEST/"differences.csv", mismatches)
    s.write_rows(DEST/"items.csv", output)
    print("verified", len(output), "rows. Different archived pairs", len(mismatches))


if __name__ == "__main__":
    main(sys.argv[1])
