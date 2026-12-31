"""Paired fixed attacks. Stream [0,1] outputs through all readers before rounding for illustration."""
from __future__ import annotations

from dataclasses import asdict
from time import perf_counter

import torch

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.evaluation.arithmetic import arithmetic_identity
from . import guidance, metrics, protocol, reference, sampling
from .reference import Observation, gaussian
from .reliability import assess, observations
from .resources import auxiliary, development, folder, res


def locked(cfg, best, native):
    v = res.read_json(folder(cfg)/"validation.json")
    info = v["identity"]
    if (info["auxiliary"] != best or info["native"] != native or "selection" not in v
            or any(vv != cfg["agdm"][k] for k, vv in info["settings"].items())):
        raise ValueError("First finish and lock validation on the same weights")
    return v["selection"], v["calibration"]["temperature"]


def archive(path, identity):
    if path.is_file():
        if res.read_json(path) != identity:
            raise ValueError(f"Protocol changed: {path}")
    else:
        atomic_json(path, identity)


def slice_observation(o, sel):
    return Observation(*(v[sel] for v in o))


def auxiliary_columns(single, multi, temp):
    result = {}
    for label, o in (("single", single), ("multi", multi)):
        result[label] = o.prob.argmax(1).tolist()
        result[label+"_confidence"] = o.prob.max(1).values.tolist()
        result[label+"_entropy"] = o.entropy.tolist()
    result.update(variance=multi.variance.tolist(), similarity=multi.consistency.tolist())
    for gate in ("entropy", "variance", "joint"):
        result["gate_"+gate] = multi.reliability(gate, temp).tolist()
    return result


def record(root, name, source, y, result, sec):
    hits = sum(a == b for a, b in zip(result["resnet18"], y, strict=True))
    atomic_json(root/(name+".json"), dict(source=source, method=name, n=len(y), correct=hits,
                                          seconds=sec, rows=result))
    print(f"{source}/{name} {hits}/{len(y)}  {sec:.1f}s", flush=True)


def persist_images(root, name, z):
    # No quantization in metrics or classifier inputs. Illustrations are 8-bit only.
    if name == "ddpm":
        res.save_tensor(root/"baseline.pt", z.cpu())
    res.save_tensor(root/(name+".pt"), (z*255).round().byte().cpu())


@torch.no_grad()
def run(cfg, device, *, repeat=0, methods=None, sources=None, smoke=False):
    data = development(cfg)
    aux, best = auxiliary(cfg, data, device)
    readers, hashes = protocol.readers(cfg, data, device)
    unet, process, native = sampling.prior(cfg, device)
    selection, temp = locked(cfg, best, native)
    settings = cfg["agdm"]
    plan = settings["fixed"]
    bank = protocol.policies(selection, settings)
    main = sampling.DDPM(unet, process, aux, settings)
    ordinary = sampling.DDPM(unet, process, readers["resnet18"], settings)
    sdes = {f"diffpure_{k}": sampling.diffpure(cfg, unet, k) for k in (70, 120)}
    test, inputs, scores, routes = protocol.test_cohort(cfg)
    if set(test.ids).intersection(data["train"].ids+data["val"].ids):
        raise ValueError("Overlapping data splits")
    y = test.labels.to(device)
    batch = plan["batch"]
    n = batch if smoke else len(y)
    seed = settings["sampling"]["seed"]+repeat*10000
    obs_seed = settings["observation"]["seed"]+repeat*10000
    brownian = plan["seed"]+repeat*10000
    root = folder(cfg)/("fixed_smoke" if smoke else f"fixed_{repeat}")
    identity = dict(n=n, ids=test.ids[:n], y=y[:n].tolist(), test_ids=json_hash(test.ids[:n]),
                    clean=res.tensor_digest([test.clean[:n], test.labels[:n]]), routes=routes,
                    selection=selection, temperature=temp, auxiliary=best, readers=hashes, native=native,
                    seed=seed, obs_seed=obs_seed, brownian=brownian, settings=plan,
                    sampling=settings["sampling"], observation=settings["observation"],
                    policies={k: asdict(v) for k, v in bank.items()}, diffpure=list(sdes),
                    arithmetic=arithmetic_identity(), torch=str(torch.__version__),
                    code={m.__name__.split(".")[-1]: file_hash(m.__file__)
                          for m in (guidance, reference, sampling, protocol, metrics)})
    archive(root/"protocol.json", identity)
    clean = test.clean[:n].to(device)
    y = y[:n]
    if methods and set(methods)-set(bank)-set(sdes):
        raise ValueError("Unknown method")
    if sources and set(sources)-set(inputs):
        raise ValueError("Unknown source")
    for source, cpu in inputs.items():
        if sources and source not in sources:
            continue
        dest = root/source
        x = cpu[:n].to(device)
        single = observations(aux, x, settings["observation"], obs_seed, batch, False)
        multi = observations(aux, x, settings["observation"], obs_seed, batch, True)
        ordinary_ref = observations(readers["resnet18"], x, settings["observation"], obs_seed, batch, False)
        if source in scores:
            diff = (ordinary_ref.prob.argmax(1).cpu() != scores[source][:n]).sum()
            if diff:
                raise ValueError(f"Cached classifier predictions differ on {diff} inputs")
        controls = protocol.gate_controls(multi, temp, selection["control"], plan["shuffle_seed"]+repeat)
        references = dict(rows=auxiliary_columns(single, multi, temp),
                          stats=assess(multi, y, temp), single_stats=assess(single, y, temp),
                          controls={k: v.tolist() for k, v in controls.items()})
        if not (dest/"reference.json").is_file():
            atomic_json(dest/"reference.json", references)
        if not (dest/"input.json").is_file():
            rows = metrics.evaluate_images(x, clean, x, x, y, readers, aux)
            record(dest, "input", source, y.tolist(), rows, 0.)
        baseline = None
        for name in [*bank, *sdes]:
            if methods and name not in methods and name != "ddpm":
                continue
            if (dest/(name+".json")).exists():
                if name == "ddpm":
                    baseline = torch.load(dest/"baseline.pt", map_location=device, weights_only=True)
                continue
            start = perf_counter()
            images = []
            for j, z in enumerate(x.split(batch)):
                if name in sdes:
                    noise = gaussian(z.shape, seed+j, z)
                    out = sdes[name](z, noise=noise, brownian_entropy=brownian+j)
                else:
                    sel = slice(j*batch, (j+1)*batch)
                    p = bank[name]
                    is_ordinary = name in ("ordinary", "adapted_ordinary")
                    ref = ordinary_ref if is_ordinary else (multi if p.multi else single)
                    control = name.removeprefix("stress_")
                    gate = controls[control][sel] if control in controls else None
                    sampler = ordinary if is_ordinary else main
                    out = sampler.run(z, p, seed+j, observation=slice_observation(ref, sel),
                                      temperature=temp, gate=gate)
                images.append(out)
            images = torch.cat(images)
            if name == "ddpm":
                baseline = images
            rows = metrics.evaluate_images(images, clean, x, baseline, y, readers, aux)
            if repeat == 0 or name == "ddpm":
                persist_images(dest, name, images)
            record(dest, name, source, y.tolist(), rows, perf_counter()-start)
    print("peak allocated MiB", torch.cuda.max_memory_allocated()/2**20, flush=True)
