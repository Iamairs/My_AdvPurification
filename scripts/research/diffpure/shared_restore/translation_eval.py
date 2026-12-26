"""Paired coordinate interventions on the fixed development and held-out MSTAR inputs."""
import argparse
import gc
import time

import torch

import assess_fidelity
import benchmark
import diagnostics as val
import fast_measure
import freeze
import frozen
import graph_step
import isolate
import panels
import reference_masks
import replay
import study as s
import train_translation as train
from advpur.research.diffpure.shared_restore import translation as tr, structure


MODES = ("low", "swap_boundary", *tr.MODES)
TEST = ("low", "equivariant")
DEST = s.DOC/"translation_eval"
REGISTERED = freeze.ROOT/"translation.json"
ROUTES = {"val": val.ROUTES, "test": ("clean", "res8_pgd", "mob8_pgd")}
OFFSETS = {"val": tr.OFFSETS, "test": tuple(tr.OFFSETS[k] for k in (0, 1, 2, 4))}


def tag(mode):
    if mode not in MODES:
        raise ValueError("Unregistered translation control")
    return "iso_low" if mode == "low" else "shift_"+mode


def network(spec, mode, device):
    if mode in ("low", "swap_boundary"):
        model, identity = isolate.load_net(spec, isolate.name("low"), device)
        if mode == "swap_boundary":
            tr.boundary(model, True)
    else:
        model, identity = train.load_net(spec, mode, device)
    return model, identity


def plan():
    primary = freeze.read(freeze.ROOT/"primary.json")
    reference = freeze.read(freeze.ROOT/"isolate.json")
    if primary != freeze.primary(primary["source"]) or reference["plan"] != s.json_hash(primary):
        raise ValueError("Different registered selection")
    originals = {m["group"]: m for m in reference["models"]}
    models = [originals[k] for k in ("iso_read", "iso_low")]
    shared, augmented = set(), set()
    for mode in tr.MODES:
        run, group = train.name(mode), tag(mode)
        folder = train.DEST/run
        cfg, done, graph = [s.read(folder/(k+".json")) for k in ("protocol", "complete", "engine")]
        control = s.read(isolate.DEST/isolate.name(tr.settings(mode)["base"])/"complete.json")
        if (done["step"] != train.STEPS or done["protocol"] != s.json_hash(cfg) or cfg["strategy"] != tr.settings(mode)
                or cfg["plan"] != s.sha(train.PLAN) or graph["protocol"] != done["protocol"]
                or done["initial"] != control["initial"] or done["control"] != control["protocol"]
                or any(v["max_abs"] for v in graph["checks"]) or done["targets"] != control["targets"]
                or done["trace"] != s.sha(folder/"trace.csv") or done["engine"] != s.sha(folder/"engine.json")):
            raise ValueError("Invalid training archive")
        shared.add((graph["draws"], done["initial"], done["targets"], done["layers"]))
        if cfg["strategy"]["augment"]:
            augmented.add(done["shifts"])
        options = {group: dict(source=cfg["objective"]["source"], periodic=cfg["strategy"]["periodic"])}
        models.append(dict(group=group, scope="all", run=run, mode=mode, parameters=done["parameters"],
                           step=train.STEPS, methods=options))
    if len(shared) != 1 or len(augmented) != 1:
        raise ValueError("Training data, kernels or shifts do not match")
    pairs = [[tag(k), tag("low")] for k in tr.MODES]+[
        [tag("equivariant"), tag("circular")], [tag("equivariant"), tag("shifted")],
        [tag("predict"), tag("equivariant")], [tag("predict"), "iso_read"]]
    return dict(tag="translation", panel=primary["panel"], plan=s.json_hash(primary),
                registered=s.sha(train.PLAN), groups=["foundation", "selected"]+[e["group"] for e in models],
                models=models, comparisons=pairs)


def code():
    return s.signatures(__file__, train.__file__, tr.__file__, graph_step.__file__, replay.__file__,
                        assess_fidelity.__file__, val.__file__, frozen.__file__, fast_measure.__file__)


class Generator:
    def __init__(self, model, mode, device):
        self.model = model
        self.source = "none" if mode == "predict" else "self"
        self.run = replay.ExactReplay(self.forward, s.BS, lambda: graph_step.cached_embedding(model, device))
        self.checked = set()

    def forward(self, x):
        z, v = tr.outputs(self.model, x, source=self.source)
        return dict(image=z, descriptor=v)

    def __call__(self, x):
        result = self.run(x)
        if len(x) not in self.checked:
            torch.testing.assert_close(result, self.forward(x), rtol=0, atol=0)
            self.checked.add(len(x))
        return result["image"], result["descriptor"]


def moved(generator, x, shift):
    z, v = generator(x.roll(shift, (-2, -1)))
    return z.roll(tuple(-i for i in shift), (-2, -1)), v


def score(nets, z, v, y):
    return dict(**assess_fidelity.readout(nets, z, y), semantic=nets["res"].backbone.fc(v).argmax(1))


def groups(spec, kind, device, model):
    if kind == "val":
        for j, rt, obs, ids, y, clean, masks in val.groups(val.metadata(), spec, device):
            yield j, rt, obs["x"], ids, y, clean, masks, None
        return
    data = panels.pack()
    support = reference_masks.get(spec, "test", data["ids"])
    meta = frozen.metadata(model)
    if meta["ids"] != s.json_hash(data["ids"]):
        raise ValueError("Unmatched test images")
    for j in range(0, len(data["ids"]), s.BS):
        sl = slice(j, j+s.BS)
        clean = data["views"]["clean"][sl].to(device)
        area = support[sl].to(device)
        masks = area, structure.masks(clean, area)
        for rt in ROUTES[kind]:
            frozen_output = frozen.batch(meta, rt, j)
            if frozen_output["ids"] != data["ids"][sl]:
                raise ValueError("Changed original image order")
            yield (j, rt, data["views"][rt][sl].to(device), data["ids"][sl],
                   data["y"][sl].to(device), clean, masks, frozen_output["pixels"][model])


def phase_check(model, x, ids):
    """Two predetermined examples only. This high-cost diagnostic is excluded from all tables."""
    selected = x[:2]
    base = tr.mean_over_phases(model, selected, batch=5)
    results = []
    for move in OFFSETS["test"][1:]:
        shifted = tr.mean_over_phases(model, selected.roll(move, (-2, -1)), batch=5)
        err = 255*(shifted.roll(tuple(-i for i in move), (-2, -1))-base)
        if err.abs().max().item() > .02:
            raise ValueError("Periodic phase-mean identity failed")
        for sid, v in zip(ids[:2], err):
            results.append(dict(sample=sid, dy=move[0], dx=move[1], shifts=256,
                                rms=v.square().mean().sqrt().item(), maximum=v.abs().max().item()))
    return results


@torch.no_grad()
def translation(spec, mode, kind, device):
    name = tag(mode)
    model, identity = network(spec, mode, device)
    dest = DEST/kind/name
    if kind == "val":
        secondary, digest = val.previous(spec, device)
        source = s.json_hash(val.metadata())
    else:
        secondary = panels.network(spec, "mob", device)
        digest = s.json_hash(s.read(panels.DEST/"protocol.json"))
        source = s.json_hash(frozen.metadata(name))
    nets = dict(res=s.paths.classifier(spec, device), other=secondary)
    n = 413 if kind == "val" else 2425
    info = dict(kind=kind, method=name, model=identity, source=source, secondary=digest, code=code(),
                current=spec["classifier"]["sha256"], shifts=[list(v) for v in OFFSETS[kind]], plan=s.sha(train.PLAN),
                routes=list(ROUTES[kind]), n=n, phase=(mode == "equivariant" and kind == "val"))
    s.paths.write_once(dest/"protocol.json", info)
    files = ("items", "phases") if info["phase"] else ("items",)
    count = n*len(ROUTES[kind])*len(OFFSETS[kind])
    if (dest/"complete.json").exists():
        done = s.read(dest/"complete.json")
        if (done["protocol"] != s.json_hash(info) or done["count"] != count
                or done["hashes"] != {k: s.sha(dest/(k+".csv")) for k in files}):
            raise ValueError("Changed measurement records")
        print("verified", kind, mode, flush=True)
        return
    start, output = time.monotonic(), []
    generator = Generator(model, mode, device)
    fidelity = fast_measure.FixedMeasures(device)
    read = replay.ExactReplay(lambda *args: score(nets, *args), s.BS)
    for j, rt, x, ids, y, clean, masks, original in groups(spec, kind, device, name):
        base, desc = generator(x)
        if original is not None:
            torch.testing.assert_close(base.cpu(), original, rtol=0, atol=0)
        if not j and rt == "pgd" and info["phase"]:
            s.write_rows(dest/"phases.csv", phase_check(model, x, ids))
        packets = []
        for off in OFFSETS[kind]:
            z, v = (base, desc) if off == (0, 0) else moved(generator, x, off)
            metrics = dict(**fidelity(z, clean, x, *masks), **read(z, v, y),
                           rms=structure.spread(z-base), maximum=(z-base).abs().flatten(1).amax(1)*255,
                           linf=(z-x).abs().flatten(1).amax(1)*255,
                           feature=(v-desc).square().mean(1).sqrt())
            packets.append(fast_measure.pack(metrics))
        batch = torch.stack(packets).cpu()
        for off, matrix in zip(OFFSETS[kind], batch):
            records = benchmark.to_records(rt, name, ids, y.cpu(), metrics, matrix)
            output.extend(dict(r, dy=off[0], dx=off[1]) for r in records)
        if j % 500 == 0 and rt == "clean":
            print(kind, name, j, round(time.monotonic()-start, 1), flush=True)
    if (len(output) != count or generator.checked != {s.BS, n % s.BS} or max(r["linf"] for r in output) > 8.001
            or any(r["rms"] != 0 for r in output if r["dy"] == r["dx"] == 0)):
        raise ValueError("Unexpected shift measurement")
    s.write_rows(dest/"items.csv", output)
    hashes = {k: s.sha(dest/(k+".csv")) for k in files}
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), hashes=hashes, count=len(output)))
    print("position", kind, name, len(output), round(time.monotonic()-start, 1), flush=True)


@torch.no_grad()
def export(spec, entry, device, series):
    group = entry["group"]
    model, identity = network(spec, entry["mode"], device)
    if entry["parameters"] != identity["parameters"] or entry["step"] != identity["step"]:
        raise ValueError("Unexpected trained weights")
    meta = dict(network=identity, entry=entry)
    if (frozen.DEST/group/"complete.json").exists():
        registered = frozen.metadata(group)
        if (registered["model"] != meta or registered["code"] != code()
                or registered["routes"] != list(panels.VIEWS) or registered["methods"] != [group]):
            raise ValueError("Different image archive")
        print("verified", group, flush=True)
        return
    generator = Generator(model, entry["mode"], device)
    info, data, _ = frozen.initialize(group, spec, [group], panels.VIEWS, meta, code(), device, series=series)
    start = time.monotonic()
    with frozen.ImageWriter(info) as writer:
        for j in range(0, len(data["ids"]), s.BS):
            sl = slice(j, j+s.BS)
            for rt in panels.VIEWS:
                if s.valid(*frozen.file(info, rt, j)):
                    continue
                x = data["views"][rt][sl].to(device)
                image, descriptor = generator(x)
                writer.submit(rt, j, data["ids"][sl], {group: image}, x, [group], extra=dict(low=descriptor.cpu()))
            if j % 500 == 0:
                print(group, j, round(time.monotonic()-start, 1), flush=True)
    series.submit(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["val", "plan", "export", "test"])
    p.add_argument("modes", nargs="*")
    p.add_argument("--device", choices=["cuda:0"])
    args = p.parse_args()
    allowed = {"val": MODES, "test": TEST, "export": tr.MODES, "plan": ()}[args.step]
    modes = args.modes or list(allowed)
    if set(modes)-set(allowed) or len(modes) != len(set(modes)):
        p.error("Unknown or duplicate translation model")
    if args.step != "plan" and not args.device:
        p.error("Select the sole visible CUDA device explicitly")
    if args.step in ("test", "val"):
        spec = s.setup(args.device)
        for mode in modes:
            translation(spec, mode, args.step, args.device)
            gc.collect()
            torch.cuda.empty_cache()
    elif args.step == "plan":
        record = plan()
        freeze.exact(REGISTERED, record)
        print(record["groups"])
    else:
        record = plan()
        if record != freeze.read(REGISTERED):
            raise ValueError("Experiment plan changed")
        spec = s.setup(args.device)
        with frozen.ArchiveSeries() as series:
            for entry in record["models"][2:]:
                if entry["mode"] in modes:
                    export(spec, entry, args.device, series)
                    gc.collect()
                    torch.cuda.empty_cache()
