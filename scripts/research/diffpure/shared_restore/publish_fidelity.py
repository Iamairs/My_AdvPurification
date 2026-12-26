"""Export one-backbone variants, including replay with additional prespecified random fields."""
import argparse
import gc
import time

import torch

import study as s
import frozen
import generate_joint
import panels
import train_fidelity
from advpur.research.diffpure.shared_restore import replacement


def load(spec, entry, device):
    if entry["run"].startswith("iso_"):
        import isolate
        net, weights = isolate.load_net(spec, entry["run"], device)
        if entry["parameters"] != weights["parameters"] or entry["step"] != weights["step"]:
            raise ValueError("Unexpected one-stage weights")
        return net, weights
    if not entry["run"].startswith("fidelity_"):
        return generate_joint.load(spec, entry, device)
    step = entry.get("step", train_fidelity.STEPS)
    net, weights = train_fidelity.load_net(spec, entry["run"], device, step)
    if entry["parameters"] != weights["parameters"]:
        raise ValueError("Unexpected integrated weights")
    return net, weights


def noise_fields(n, extra, device):
    out = {}
    for seed in extra:
        if seed == 772 or seed in out:
            raise ValueError("Use distinct seeds")
        rng = torch.Generator(device=device).manual_seed(seed)
        out[seed] = torch.cat([torch.randn(min(s.BS, n-j), 1, 128, 128, device=device, generator=rng).cpu()
                              for j in range(0, n, s.BS)])
    return out


@torch.no_grad()
def main(spec, entry, device, *, series=None):
    group = entry["group"]
    methods = entry["methods"]
    model, identity = load(spec, entry, device)
    fields = noise_fields(2425, entry.get("extra_fields", []), device)
    main = generate_joint.Generator(model, methods, device)
    repeat = {name: cfg for name, cfg in methods.items() if cfg["source"] == "pair"}
    extras = generate_joint.Generator(model, repeat, device) if fields else None
    cols = list(methods)+[f"{name}_seed{seed}" for seed in fields for name in repeat]
    routes = {"all": panels.VIEWS, "original": s.TEST}[entry["scope"]]
    code = s.signatures(__file__, train_fidelity.__file__, generate_joint.__file__, generate_joint.replay.__file__,
                        generate_joint.refinement.__file__, generate_joint.bias.__file__, replacement.__file__,
                        generate_joint.graph_step.__file__, generate_joint.joint.__file__)
    meta = dict(network=identity, entry=entry, additional={str(k): s.ct.fingerprint([v]) for k, v in fields.items()})
    info, data, field = frozen.initialize(group, spec, cols, routes, meta, code, device, series=series)
    perm = None
    if "shuffle" in main.names:
        perm = replacement.permutation(torch.zeros(len(field), dtype=torch.long), "random")
        s.paths.write_once(frozen.DEST/group/"permutation.json",
                           dict(sha256=s.json_hash(perm.tolist()), seed=260917, labels_used=False))
    started = time.monotonic()
    with frozen.ImageWriter(info) as writer:
        for j in range(0, len(field), s.BS):
            sl = slice(j, j+s.BS)
            eps = field[sl].to(device)
            for rt in routes:
                if s.valid(*frozen.file(info, rt, j)):
                    continue
                x = data["views"][rt][sl].to(device)
                alt = (data["views"][rt][perm[sl]].to(device), field[perm[sl]].to(device)) if perm is not None else None
                images, features = main(x, eps, alt)
                if j == 0:
                    for name, cfg in methods.items():
                        if cfg["source"] not in ("shuffle", "mean"):
                            expected = generate_joint.deployed(model, cfg)(x, eps)
                            torch.testing.assert_close(images[name], expected, rtol=0, atol=0)
                for seed, noise in fields.items():
                    other, state = extras(x, noise[sl].to(device))
                    images.update({f"{name}_seed{seed}": v for name, v in other.items()})
                    features["pair_"+str(seed)] = state["pair"]
                writer.submit(rt, j, data["ids"][sl], images, x, list(images), extra=features)
            if j % 400 == 0 or j+s.BS >= len(field):
                print(group, j, round(time.monotonic()-started, 1), s.gpu_memory(device), flush=True)
    if series is None:
        frozen.finish(info, data)
    else:
        series.submit(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("plan")
    p.add_argument("--groups", nargs="+")
    args = p.parse_args()
    settings = s.setup(args.device)
    entries = s.read(s.paths.ROOT/args.plan)["models"]
    selected = args.groups or [e["group"] for e in entries]
    if set(selected)-{e["group"] for e in entries}:
        p.error("Unregistered group")
    with frozen.ArchiveSeries() as series:
        for item in entries:
            if item["group"] in selected:
                main(settings, item, args.device, series=series)
                # Graphs contain bound methods. Release cycles before constructing the next model.
                gc.collect()
                torch.cuda.empty_cache()
