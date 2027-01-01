"""Paired image generation and frozen readouts on a locked fixed-attack cohort."""

import time

import torch

from ....common.artifacts import file_hash, json_hash
from ....common.models.diffusion import DiffusionPurifier
from ..mstar_linear import inference as prior_inference
from ..paired_displacement import mechanism
from ..reference_mechanism.image_measures import measures
from . import ablate, cohort, model, protocol as p, readers, train
from .inference import PRIMARY

DOC = cohort.DOC
CONSTANTS = {"constant": ("dual", 1.0, 0.75), "pixel75": ("pixel", 0.75, 0.75),
             "texture75": ("texture", 0.0, 0.75)}
LEARNED = {
    "Q": PRIMARY, "pixel": "standard_pixel_dynamic_100", "tied": "standard_tied_dynamic_100",
    "texture": "standard_texture_dynamic_100", "global": "standard_global_dynamic_100",
    "raw_S": "raw_dual_dynamic_100", "A_B": "weak_dual_dynamic_100", "filter": "filter_dual_dynamic_100",
    "fixed": "standard_dual_fixed_100", "floor": "standard_dual_floor_100", "upper": "standard_dual_upper_100",
    "ce": "standard_dual_ce_100", "mse": "standard_dual_reconstruction_0",
    "dynamic3": "standard_dual_dynamic_3", "dynamic10": "standard_dual_dynamic_10",
    "dynamic30": "standard_dual_dynamic_30", "texture30": "standard_texture_dynamic_30",
    "upper30": "standard_dual_upper_30", "ce30": "standard_dual_ce_30",
}
METRICS = ("rmse", "ssim", "bright_iou", "edge_cos")


def selection():
    rows = {r["name"]: r for key in ("supervision", "ablation", "matched") for r in ablate.records(key)}
    if ablate.choose(ablate.records("supervision"))["name"] != PRIMARY:
        raise ValueError("Revisit the locked primary before comparing")
    return {k: dict(name=name, sha256=rows[name]["sha256"]) for k, name in LEARNED.items()}


def register():
    # Pin scientific inputs separately from transient result caches.
    history = p.report()
    lock = dict(learned=selection(), primary="Q", reference="S", constants={k: list(v) for k, v in CONSTANTS.items()},
                dataset=json_hash(p.read(DOC / "cohort.json")), groups=json_hash(p.read(DOC / "attacks.json")),
                direct=json_hash(p.read(DOC / "readouts.json")), model=p.WEIGHT,
                mlp100_180=history["readouts"]["direct75_120"]["sha256"],
                native=history["stages"]["native"]["sha256"], metrics=list(METRICS),
                native_level=120, SDE_entropy="test_seed + 50000 + batch_start",
                claim="fixed classifier attacks, one field per original, no adaptive attack")
    cohort.register(DOC / "lock.json", lock)
    return lock


def constant(pair, spec):
    mode, a, u = spec
    gates = pair.light.new_tensor([a, u]).view(1, 2, 1, 1).expand(len(pair.light), -1, -1, -1)
    return model.fuse(pair, gates, mode)


def local(pur, a, z, mixers):
    """Share only exact common computations. Recompute from the actual input, never a training cache."""
    v = model.paths(pur, a, z)
    pairs = {key: model.from_paths(a, v, key) for key in ("standard", "raw", "weak")}
    pairs["filter"] = model.filtered(a)
    pair = pairs["standard"]
    views = dict(input=a, B=pair.light, S=pair.strong, ddim20=v.plain, first=v.first)
    views.update({k: constant(pair, spec) for k, spec in CONSTANTS.items()})
    gates = {}
    for key, (net, trial) in mixers.items():
        data = pairs[trial.pair]
        w = net.weights(data.features)
        views[key] = model.fuse(data, w, trial.mode)
        if key in ("Q", "texture"):
            gates[key] = w
    return views, v, gates


def previous(pur, same_cost, v, a, z):
    # Two guided paths reuse d+ and d-. No re-use of the unguided DDIM output.
    plus, _ = mechanism.path(pur, a, z, v.dp, ())
    minus, _ = mechanism.path(pur, a, -z, v.dn, ())
    both = dict(raw=a, dp=v.dp, dn=v.dn, wide=plus, other=minus)
    t = torch.full((len(a),), 119, device=a.device, dtype=torch.long)
    initial = same_cost.process.q_sample(2 * a - 1, t, noise=z)
    plain22 = ((same_cost._reverse(initial) + 1) * 0.5).clamp(0, 1)
    return dict(ddim22=plain22, guided=plus, variance=mechanism.project(
        0.5 * (plus + minus), *mechanism.target(plus, minus)),
        shrink=mechanism.shrink(plus, minus), bounded=mechanism.bounded(both))


def weight_summary(w):
    a, u = w.unbind(1)
    return torch.stack([x.flatten(1).mean(1) for x in (
        a, u, (a - u).abs(), (a < .05).float(), (a > .95).float(),
        (u < .05).float(), (u > .95).float())], dim=1)


class Comparison:
    def __init__(self, cfg, root, device, lock):
        self.nets = readers.readers(cfg, device)
        self.direct = readers.Direct(root, self.nets, device)
        self.historical, _ = prior_inference.load_trained("direct75_120", device)
        self.pur = self.historical.purifier
        if p.resources.tensor_digest(self.pur.model.state_dict().values()) != p.report()["stages"]["direct75_120"]["ema"]:
            raise ValueError("Expected direct75 EMA")
        self.same_cost = DiffusionPurifier(self.pur.model, self.pur.process, self.pur.model_config,
                                            dict(self.pur.sampling, sampling_steps=22)).eval()
        self.mixers = {key: train.load(root, item["name"], device, sha=item["sha256"])
                       for key, item in lock["learned"].items()}

    def images(self, a, z):
        views, v, gates = local(self.pur, a, z, self.mixers)
        views.update(previous(self.pur, self.same_cost, v, a, z))
        direct = self.direct.decisions(v.first)
        # The published-in-project 100/180 readout uses the mean of both observed descriptors' predictions.
        _, positive = self.historical.observe(a, z)
        _, negative = self.historical.observe(a, -z)
        direct["historic_resnet"] = self.historical.classifier.backbone.fc(
            (positive + negative) * 0.5).argmax(1, keepdim=True)
        return views, direct, gates


def evaluate(nets, views, x, a):
    data = {}
    for key, q in views.items():
        if q.shape != x.shape or q.dtype != torch.float32:
            raise ValueError("Wrong output type or dimensions")
        pred = torch.stack([nets[k](q).argmax(1) for k in cohort.READERS], dim=1)
        quality = measures(q, x)
        errors = torch.stack([quality[k] for k in METRICS], dim=1)
        change = (q - a).square().flatten(1).mean(1).sqrt() * 255
        data[key] = dict(pred=pred, quality=errors, change=change)
    bounds = torch.stack([v.amin() for v in views.values()] +
                         [1 - v.amax() for v in views.values()])
    if not torch.isfinite(bounds).all() or bounds.min() < 0:
        raise ValueError("Non-finite or out-of-range output")
    return data


def merge(batches):
    if isinstance(batches[0], dict):
        if any(list(b) != list(batches[0]) for b in batches):
            raise ValueError("Inconsistent methods within a condition")
        return {k: merge([b[k] for b in batches]) for k in batches[0]}
    result = torch.cat(batches).cpu()
    if not result.isfinite().all():
        raise ValueError("Invalid evaluation value")
    return result


def result_path(root, family, index):
    return root / "comparison" / family / f"{index:02d}.pt"


def stamp(lock, family, route):
    return dict(lock=json_hash(lock), family=family, route=route, code=file_hash(__file__),
                torch=str(torch.__version__))


def load_results(root, family, index, lock):
    return p.cp.cached(result_path(root, family, index), stamp(lock, family, cohort.routes()[index]))


def verified_input(chips, ar, record, route, nets, device, batch):
    if route == "clean":
        return chips.clean
    x, pred, meta = cohort.attacked(chips, ar, record, route)
    if meta != p.read(DOC / "attacks.json")[route]:
        raise ValueError(f"Changed attack: {route}")
    src = route.split("/")[0]
    actual = torch.cat([nets[src](a.to(device)).argmax(1).cpu() for a in x.split(batch)])
    if not torch.equal(actual, pred):
        raise ValueError(f"Source replay differs on {route}, mismatches: {int((actual != pred).sum())}")
    return x


@torch.no_grad()
def evaluate_family(cfg, plan, root, device, family):
    lock = register()
    chips, fields, ar, record = cohort.cohort(cfg, plan)
    if family == "main":
        system = Comparison(cfg, root, device, lock)
        nets = system.nets
    elif family == "native":
        native, _ = prior_inference.load_trained("native", device)
        nets = readers.readers(cfg, device)
        if native.noise_steps != lock["native_level"] or native.rand_t:
            raise ValueError("Expected fixed-start native DiffPure")
    else:
        raise ValueError(family)
    batch = record["batch"]
    for index, route in enumerate(record["routes"]):
        path = result_path(root, family, index)
        if path.with_suffix(".json").is_file():
            load_results(root, family, index, lock)
            print("verified", family, index, route, flush=True)
            continue
        start = time.monotonic()
        inputs = verified_input(chips, ar, record, route, nets, device, batch)
        batches = []
        for offset in range(0, len(chips), batch):
            sl = slice(offset, offset + batch)
            x, a, z = [v[sl].to(device) for v in (chips.clean, inputs, fields)]
            if family == "main":
                views, direct, gates = system.images(a, z)
            else:
                out = native(a, noise=z, brownian_entropy=record["seed"] + 50000 + offset)
                views, direct, gates = {"native": out}, {}, {}
            data = evaluate(nets, views, x, a)
            batches.append(dict(images=data, direct=direct, gates={k: weight_summary(v) for k, v in gates.items()}))
        values = merge(batches)
        if family == "main":
            if not torch.equal(values["images"]["input"]["change"], torch.zeros(len(chips))):
                raise ValueError("Input pixels changed")
        p.cp.stamped_save(path, values, stamp(lock, family, route))
        print(family, index + 1, len(record["routes"]), route, round(time.monotonic() - start, 2), "s",
              torch.cuda.max_memory_allocated() // 2**20, "MiB", flush=True)


def run(cfg, plan, root, device):
    for family in ("main", "native"):
        evaluate_family(cfg, plan, root, device, family)
        torch.cuda.empty_cache()
