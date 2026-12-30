"""Post-hoc interventions at two low DDIM starts with a fixed 100/100 reference."""
from __future__ import annotations

from collections import defaultdict

import torch

from .....common.artifacts import file_hash, json_hash
from ...mstar_linear.resources import save_tensor, tensor_digest
from ...reference_mechanism.ablation import estimate
from .. import evaluate as previous, measure as m, observation, prior, protocol as p
from . import chain, evaluate as ev, fit


def rms(delta):
    return delta.square().mean((1, 2, 3), keepdim=True).sqrt()


def equal_length(x, direction, radius):
    """Match each image's RMS *after* clipping. This is a measurement, not an attack gradient."""
    if x.ndim != 4 or direction.shape != x.shape or radius.shape != (len(x), 1, 1, 1):
        raise ValueError("Unpaired image updates")
    lo = torch.zeros_like(radius)
    hi = 2*radius/rms(direction).clamp_min(1.e-12)

    def move(step):
        return (x+step*direction).clamp(0, 1)

    for _ in range(5):
        hi = torch.where(rms(move(hi)-x) < radius, hi*2, hi)
    if (rms(move(hi)-x) < radius-1.e-7).any():
        raise ValueError("Cannot match the DDIM modification magnitude")
    for _ in range(24):
        mid = (lo+hi)*.5
        less = rms(move(mid)-x) < radius
        lo, hi = torch.where(less, mid, lo), torch.where(less, hi, mid)
    out = move(hi)
    torch.testing.assert_close(rms(out-x), radius, rtol=0, atol=1.e-7)
    return out


def controls(x, first, ddim, noise, seed):
    radius = rms(ddim-x)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # One common permutation for R, G and B of each image, different for different images.
    order = torch.rand((len(x), x.shape[2]*x.shape[3]), generator=rng).argsort(1).to(x.device)
    permuted = (ddim-x).flatten(2).gather(2, order[:, None].expand(-1, 3, -1)).reshape_as(x)
    directions = dict(noise=noise, blur=observation.blur_rgb(x, 1)-x, shuffled=permuted, scaled_first=first-x)
    return dict(first=first, ddim=ddim,
                **{key: equal_length(x, v, radius) for key, v in directions.items()})


@torch.no_grad()
def batch(model, x, z, h, reader100, seed):
    pur = model.purifier
    first = estimate(pur.process, pur.noise_model, x, z, model.actual, model.actual)
    base = model.generate(x, z, verify_first=first)
    images = controls(x, first, base, z, seed)
    images.update({key+"_guided": ev.corrected(model, v, h) for key, v in images.items()})
    _, refs = model.features(x, z, (100, 100, reader100))
    torch.testing.assert_close(refs["target"], h, atol=0, rtol=0)
    images["inside100"] = model.generate(x, z, target=h, verify_first=first)
    images["single100"] = ev.corrected(model, base, refs["single"])
    images["pair100"] = ev.corrected(model, base, refs["pair"])
    images["first_single100"] = ev.corrected(model, first, refs["single"])
    images["inside_single100"] = model.generate(x, z, target=refs["single"], verify_first=first)
    ev.finite_images(images, x.shape)
    return images


@torch.no_grad()
def run(cfg, device, policy):
    folder = fit.root(cfg)/"evaluation"
    meta = p.read(folder/"manifest.json")
    test = p.samples(cfg, "test")
    net, _ = p.classifier(cfg, test, device)
    fixed, records = ev.fixed_inputs(cfg, net, test, device)
    master, prior_meta = prior.load_prior(cfg, None, "mirror", device)
    fit.check_manifest(cfg, meta["training"], test, prior_meta, policy)
    nets, archive = ev.readers(cfg, meta["training"], device)
    fields = ev.fields(cfg, test, device)
    if records != meta["raw"] or meta["readers"] != archive or meta["code"] != ev.source():
        raise ValueError("Prior experiment changed")
    for level in (20, 40):
        model = chain.LevelRestore(*chain.samplers(cfg, master, level), net, nets[level, level]).eval()
        evaluate_level(folder, meta, model, test, fixed, fields, nets[100, 100], device)
    print("controls completed, peak MiB", torch.cuda.max_memory_allocated(device)//2**20, flush=True)


@torch.no_grad()
def evaluate_level(folder, meta, model, test, fixed, fields, reader100, device):
    level = model.actual
    name = f"direction_{level:03d}"
    net = model.classifier
    identity = dict(parent=json_hash(meta), level=level, reference=100, seed=529900,
                    scope="post_hoc_matched_displacement", code=p.code(__file__, observation.controls.__file__))
    previous.record(folder, name, meta, identity)
    for j, draw in enumerate(ev.DRAWS):
        key_draw = name+"_"+draw
        if (folder/(key_draw+".json")).exists():
            saved = previous.recover(folder, key_draw, identity)
            for filename, digest in saved["files"].items():
                if file_hash(folder/filename) != digest:
                    raise ValueError("Changed intervention images")
            continue
        prefix = previous.recover(folder, ev.token("ddim", 180, draw), meta)
        original = previous.recover(folder, ev.token("ddim", level, draw), meta)
        matched = previous.recover(folder, ev.token("ddim", 100, draw), meta)
        path = folder/("anchors_"+draw+".pt")
        if file_hash(path) != prefix["files"][path.name]:
            raise ValueError("Wrong anchors")
        anchors = torch.load(path, map_location="cpu", weights_only=True)
        result, clean, examples = {}, None, {}
        for route, images in fixed.items():
            h = anchors[route]["target100"]
            if tensor_digest([h]) != matched["routes"][route]["target"]:
                raise ValueError("Wrong 100 reference")
            groups = defaultdict(list)
            for s in observation.slices(len(images), meta["training"]["config"]["eval_batch"]):
                seed = identity["seed"]+j*1000+s.start
                for key, val in batch(model, images[s].to(device), fields[draw][s].to(device),
                                      h[s].to(device), reader100, seed).items():
                    groups[key].append(val.cpu())
            outputs = {k: torch.cat(v) for k, v in groups.items()}
            pred = {k: m.pr.encode(torch.cat([net(v.to(device)).argmax(1).cpu() for v in x.split(100)]))
                    for k, x in outputs.items()}
            for key, baseline in (("ddim", "ddim"), ("first", "first"), ("ddim_guided", "ref100")):
                expected = original["routes"][route]
                if tensor_digest([outputs[key]]) != expected["images"][baseline] or pred[key] != expected["pred"][baseline]:
                    raise ValueError(f"The full precision {level}-level anchor did not replay")
            length = {k: rms(v-images).flatten()*255 for k, v in outputs.items()}
            error = max(float((length[k]-length["ddim"]).abs().max())
                        for k in ("noise", "blur", "shuffled", "scaled_first"))
            result[route] = dict(pred=pred, max_gap=error, rms={k: float(v.mean()) for k, v in length.items()},
                                 target=tensor_digest([h]), images={k: tensor_digest([v]) for k, v in outputs.items()},
                                 quality=ev.score(outputs, test.clean, clean))
            if route == "clean":
                clean = outputs
            if draw == "test":
                ids = [i for i in range(10) if route == "clean" or route == p.PRIMARY[i % 3]]
                examples[route] = {k: v[ids].clone() for k, v in outputs.items()}
            print(level, draw, route, "RMS error", error, "correct of 200",
                  {k: int((m.pr.decode(v) == test.labels).sum()) for k, v in pred.items()}, flush=True)
        files = {}
        if examples:
            filename = key_draw+".pt"
            files[filename] = save_tensor(folder/filename, examples)
        previous.record(folder, key_draw, identity, dict(routes=result, files=files))
