"""Separate guidance, spatial correction and old-weight recovery on the validation examples."""
import sys
import time

import torch

import study as s
import fit_local as fit
import diagnostics as val
from advpur.research.diffpure.shared_restore import guided, cues, fusion

ROOT = s.ROOT/"variants"
DEST = s.DOC/"variants"
SEED = 9261


def weights(device, identity):
    nets, hashes = {}, {}
    for recipe in ("mixed", "color"):
        for mode in fit.MODES:
            key = recipe+"_"+mode
            nets[key], hashes[key] = fit.restored(fit.tag(recipe, mode, fit.SEED), device, identity)
    return nets, hashes


def reference_controls(meta):
    g = torch.Generator(device="cpu").manual_seed(SEED)
    order = torch.randperm(413, generator=g)
    perm = torch.empty_like(order)
    perm[order] = order.roll(1)
    if (perm == torch.arange(413)).any() or len(set(perm.tolist())) != 413:
        raise ValueError("Invalid reference permutation")
    shuffled = {rt: [] for rt in val.ROUTES}
    for j in range(0, 413, s.BS):
        record = val.batch(meta, j)
        for rt in val.ROUTES:
            shuffled[rt].append(record["routes"][rt]["v"])
    return {k: torch.cat(v)[perm] for k, v in shuffled.items()}, perm


def variants(model, heads, record, other):
    x, ref, low = record["x"], record["v"], record["low8"]
    classifier = model.classifier
    yield "raw", x
    yield "ddim", record["ddim"]
    yield "pair", record["pair"]
    yield "low8", low
    yield "direct", guided.corrected(classifier, x, x, ref)
    z = guided.corrected(classifier, x, low, ref)
    yield "low8_direct", z
    yield "low8_box", guided.box(x, z)
    yield "low8_reduce", x+.8*(z-x)
    yield "low8_protect", x+(1-.75*guided.agreement(classifier, x, ref))*(z-x)
    for name, v in (("shuffle", other), ("mean", model.reader.output_center.expand_as(ref))):
        shifted = guided.corrected(classifier, x, low, v)
        yield "low8_"+name, shifted
        yield "low8_"+name+"_matched", guided.match_size(low, shifted, z)
    for power in (1.5, 2., 3.):
        start = guided.low_start(x, low, power)
        yield f"low8_x{power}", start
        yield f"low8_x{power}_direct", guided.corrected(classifier, x, start, ref)
    for name, head in heads.items():
        base = head(x, record["f"])
        yield name, base
        if name in ("mixed_all", "mixed_low", "color_low", "color_all", "mixed_input", "mixed_early"):
            z = guided.corrected(classifier, x, base, ref)
            yield name+"_direct", z
            yield name+"_box", guided.box(x, z)
            if name in ("mixed_all", "mixed_low"):
                yield name+"_fit06", guided.corrected(classifier, x, base, ref, strength=.6)
                yield name+"_half", (base+z)*.5
                yield name+"_protect", x+(1-.75*guided.agreement(classifier, x, ref))*(z-x)
    # Omit the semantic or spatial channels, or replace them consistently in the same trained head.
    full = record["f"]
    for name, mode in (("no_map", "semantic"), ("no_sem", "maps"), ("no_early", "low")):
        yield "all_"+name, heads["mixed_all"](x, cues.masked(full, mode))
    shifted = full.clone()
    shifted[:, 5] = full[:, 5].roll((27, -21), (-2, -1))
    yield "all_moved", heads["mixed_all"](x, shifted)
    altered = cues.fields(model, x, observed=(record["u"], other))
    yield "all_shuffle", heads["mixed_all"](x, altered)
    reversed_field = full.clone()
    reversed_field[:, 6:] *= -1
    yield "all_reverse", heads["mixed_all"](x, reversed_field)


@torch.no_grad()
def main(device):
    spec = s.setup(device)
    model, identity = s.model(spec, device)
    test, old = val.previous(spec, device)
    heads, keys = weights(device, identity)
    meta = val.metadata()
    reference, perm = reference_controls(meta)
    info = dict(inputs=s.json_hash(meta), heads=keys, old=old, seed=SEED, permutation=s.json_hash(perm.tolist()),
                code=s.signatures(__file__, val.__file__, guided.__file__, fusion.__file__))
    s.paths.write_once(DEST/"protocol.json", info)
    output, start = [], time.monotonic()
    for j, rt, d, ids, y, clean, masks in val.groups(meta, spec, device):
        path, key = ROOT/f"{rt}_{j:04d}.pt", [s.json_hash(info), rt, j]
        if not s.valid(path, key):
            proposals = variants(model, heads, d, reference[rt][j:j+s.BS].to(device))
            part = list(val.measure(dict(res=model.classifier, other=test), rt, proposals, d["x"], y, ids, clean, masks))
            s.save(path, part, key)
        output.extend(s.load(path, key))
        if rt == "old" and j % 50 == 0:
            print(j, round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    val.summary(output, DEST)


if __name__ == "__main__":
    main(sys.argv[1])
