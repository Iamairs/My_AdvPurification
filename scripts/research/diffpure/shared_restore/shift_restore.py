"""Translate full fields and undo only the image shift. Never use a target center or azimuth."""
import argparse
import time

import torch

import study as s
import frozen
import panels
import replay
import publish_fidelity
import generate_joint
import representation as rep
import reference_masks
import fast_measure
import benchmark
from advpur.research.diffpure.shared_restore import structure

ROOT = s.ROOT/"position"
DEST = s.DOC/"position"
OFFSETS = ((0, 0), (3, -5), (16, -16), (-16, 16), (-29, 21))


def different(images, unshifted, clean, x):
    scale = structure.spread(unshifted-x)
    err = structure.spread(images-unshifted)
    return dict(relative_shift=err/scale.clamp_min(.01), change_rms=err,
                raw_error=structure.spread(x-clean), changed=scale)


@torch.no_grad()
def main(spec, plan, device):
    entry = next(r for r in plan["models"] if "integrated" in r["methods"])
    model, identity = publish_fidelity.load(spec, entry, device)
    source = frozen.metadata(entry["group"])
    inputs = panels.pack()
    ids, y = inputs["ids"], inputs["y"]
    labels = y.to(device)
    field = publish_fidelity.noise_fields(len(ids), [771], device)[771]
    # The extra field separately tests the behavior on a fresh draw. It is
    # shifted with the observation, preserving the local noise realization.
    methods = list(dict.fromkeys([plan["primary"], plan["early"], plan["low"]]))
    options = {k: entry["methods"][k] for k in methods}
    generator = generate_joint.Generator(model, options, device)
    routes = s.TEST
    dest = DEST/plan["tag"]
    info = dict(plan=s.json_hash(plan), checkpoint=identity, input=s.json_hash(source),
                methods=methods, offsets=[list(o) for o in OFFSETS], n=len(ids), routes=list(routes),
                seed=771, field=s.ct.fingerprint([field]), steps="roll input and noise, restore, undo roll",
                code=s.signatures(__file__, publish_fidelity.__file__, generate_joint.__file__, replay.__file__,
                                  benchmark.__file__, rep.__file__, fast_measure.__file__))
    s.paths.write_once(dest/"protocol.json", info)
    support = reference_masks.get(spec, "test", ids)
    banks = rep.gallery(device)
    nets = {k: panels.network(spec, k, device) for k in rep.NAMES}
    score = replay.ExactReplay(lambda *args: rep.evaluate(nets, banks, *args), s.BS)
    measure = fast_measure.FixedMeasures(device)
    started, tables = time.monotonic(), {}
    for rt in routes:
        output = []
        for j in range(0, len(field), s.BS):
            path, key = ROOT/plan["tag"]/rt/f"{j:04d}.pt", [s.json_hash(info), rt, j]
            if not s.valid(path, key):
                sl, parts = slice(j, j+s.BS), {}
                x, clean = [inputs["views"][v][sl].to(device) for v in (rt, "clean")]
                eps = field[sl].to(device)
                area = support[sl].to(device)
                dark = structure.masks(clean, area)
                index = torch.arange(j, j+len(x), device=device)
                target, mask = rep.matches(labels, index)
                standard = frozen.batch(source, rt, j)
                if standard["ids"] != ids[sl]:
                    raise ValueError("Unpaired deterministic position reference")
                for off in OFFSETS:
                    a, b = [v.roll(off, (-2, -1)) for v in (x, eps)]
                    shifted, _ = generator(a, b)
                    if off == (0, 0):
                        primary = shifted
                        stored = {k: standard["pixels"][k].to(device) for k in methods}
                        diff = {k: structure.spread(primary[k]-stored[k]) for k in methods}
                        for method in methods:
                            if options[method]["source"] in ("self", "off"):
                                torch.testing.assert_close(primary[method], stored[method],
                                                           atol=0, rtol=0)
                        if j == 0:
                            for method in methods:
                                expected = generate_joint.deployed(model, options[method])(x, eps)
                                torch.testing.assert_close(primary[method], expected, atol=0, rtol=0)
                    for method in methods:
                        image = shifted[method].roll((-off[0], -off[1]), (-2, -1))
                        metrics = dict(**measure(image, clean, x, area, dark), **score(image, target, index, mask),
                                       **different(image, primary[method], clean, x),
                                       field_rms=diff[method])
                        parts[method, off] = metrics
                buffer = torch.stack([fast_measure.pack(col) for col in parts.values()]).cpu()
                rows = []
                for ((method, off), metrics), values in zip(parts.items(), buffer):
                    batch = benchmark.to_records(rt, method, ids[sl], y[sl], metrics, values)
                    rows.extend(dict(r, dy=off[0], dx=off[1]) for r in batch)
                s.save(path, rows, key)
            output.extend(s.load(path, key))
        if len(output) != len(ids)*len(OFFSETS)*len(methods):
            raise ValueError("Incomplete shift study")
        s.write_rows(dest/(rt+".csv"), output)
        tables[rt] = s.sha(dest/(rt+".csv"))
        print(rt, len(output), round(time.monotonic()-started, 1), s.gpu_memory(device), flush=True)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), hashes=tables))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("plan")
    args = p.parse_args()
    settings = s.setup(args.device)
    torch.cuda.set_per_process_memory_fraction(.34, args.device)
    main(settings, s.read(s.paths.ROOT/args.plan), args.device)
