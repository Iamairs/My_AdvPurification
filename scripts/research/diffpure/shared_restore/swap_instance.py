"""Only after a model is fixed, replace its paired high or low descriptor for causal diagnostics."""
import argparse
import time

import torch

import study as s
import frozen
import generate_joint
import panels
import publish_fidelity
import freeze
from advpur.research.diffpure.shared_restore import replacement, refinement


GROUP = "identity_check"
SOURCES = ("pair", "low")
SWAPS = ("within", "between")
METHODS = [src+"_"+kind for src in SOURCES for kind in SWAPS]


def paired_fields(y):
    return {kind: replacement.permutation(y, kind, seed=260917) for kind in SWAPS}


def controls(model, generator, original, idx, substitutes, x, options, start):
    """Apply the decoder to the original input. Never change any skip tensor or spatial coordinate."""
    images = {}
    for key in SOURCES:
        reference, adjust = original[key], options[key].get("adjust", {})
        for kind, selection in substitutes.items():
            hint = reference[selection[idx]].contiguous()
            z = generator.low(x, hint)["image"]
            image = refinement.correct(x, z, **adjust)
            images[key+"_"+kind] = image
            if start == 0:
                direct = refinement.correct(x, model.estimate(x, hint)[0], **adjust)
                torch.testing.assert_close(image, direct, atol=0, rtol=0)
    return images


def descriptor(meta, data, route, device):
    rows = {k: [] for k in SOURCES}
    for j in range(0, len(data["y"]), s.BS):
        batch = frozen.batch(meta, route, j)
        if data["ids"][j:j+s.BS] != batch["ids"]:
            raise ValueError("Incorrect descriptor ordering")
        for key in SOURCES:
            rows[key].append(batch["extra"][key])
    return {k: torch.cat(parts).to(device) for k, parts in rows.items()}


@torch.no_grad()
def run(spec, plan, device):
    entry = next(r for r in plan["models"] if "integrated" in r["methods"])
    key = dict(pair=plan["early"], low=plan["low"])
    options = {k: entry["methods"][method] for k, method in key.items()}
    if options["low"]["source"] != "self" or options["pair"]["source"] != "pair":
        raise ValueError("Need both registered feedback options")
    model, identity = publish_fidelity.load(spec, entry, device)
    source = frozen.metadata(entry["group"])
    inputs = panels.pack()
    if source["model"]["network"] != identity or source["ids"] != s.json_hash(inputs["ids"]):
        raise ValueError("Changed original descriptors")
    mapping = paired_fields(inputs["y"])
    match = {k: s.json_hash(index.tolist()) for k, index in mapping.items()}
    indices = {k: v.to(device) for k, v in mapping.items()}
    meta = dict(network=identity, plan=s.json_hash(plan), source=s.json_hash(source), options=options, switches=match,
                scope="label_based_mechanism_diagnostic_only", tests=list(SWAPS), seed=260917)
    code = s.signatures(__file__, publish_fidelity.__file__, generate_joint.__file__, replacement.__file__,
                        refinement.__file__, generate_joint.replay.__file__)
    del inputs
    info, data, _ = frozen.initialize(GROUP, spec, METHODS, panels.VIEWS, meta, code, device)
    start = time.monotonic()
    runner = generate_joint.Generator(model, options, device)
    with frozen.ImageWriter(info) as writer:
        for rt in panels.VIEWS:
            reference = descriptor(source, data, rt, device)
            for j in range(0, len(data["y"]), s.BS):
                if s.valid(*frozen.file(info, rt, j)):
                    continue
                sl = slice(j, j+s.BS)
                stored = frozen.batch(source, rt, j)
                x = data["views"][rt][sl].to(device)
                for k, name in key.items():
                    unchanged = runner.low(x, reference[k][sl])["image"]
                    image = refinement.correct(x, unchanged, **options[k].get("adjust", {}))
                    torch.testing.assert_close(image.cpu(), stored["pixels"][name], rtol=0, atol=0)
                changes = controls(model, runner, reference, sl, indices, x, options, j)
                writer.submit(rt, j, data["ids"][sl], changes, x, METHODS)
            print(rt, round(time.monotonic()-start, 1), flush=True)
    frozen.finish(info, data)
    pairs = [[key[k], k+"_"+kind] for k in SOURCES for kind in SWAPS]
    pairs.extend([[k+"_within", k+"_between"] for k in SOURCES])
    record = dict(tag=GROUP, primary=s.json_hash(plan), panel=plan["panel"], groups=["foundation", entry["group"], GROUP],
                  comparisons=pairs, scope=meta["scope"], methods=key, matches=match)
    freeze.exact(freeze.ROOT/(GROUP+".json"), record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("plan")
    args = p.parse_args()
    run(s.setup(args.device), s.read(s.paths.ROOT/args.plan), args.device)
