"""One fixed development grid and six additional frozen image outputs for the paired path study."""
import argparse
import gc
import statistics
import time

import torch

import assess_fidelity as assess
import diagnostics as val
import freeze
import frozen
import graph_step
import isolate
import panels
import replay
import study as s
import train_trajectory as train
from advpur.research.diffpure.shared_restore import trajectory as flow


MODES = ("low", *flow.MODES)
DEFAULT = {"low": 1, "single": 1, "bridge": 4, "bridge_single": 4, "rollout": 2}
DEST = s.DOC/"trajectory_val"


def methods(mode, dev):
    count = DEFAULT[mode]
    tag = "iso_low" if mode == "low" else "path_"+mode
    def settings(n, source="update", fixed=False):
        return dict(steps=n, single=mode in ("single", "bridge_single"), source=source, constant_time=fixed)
    variants = {tag: settings(count)}
    if count > 1 and (dev or mode == "bridge"):
        variants[tag+"_one"] = settings(1)
        variants[tag+"_fixed"] = settings(count, "fixed")
    if dev:
        if count == 1:
            variants[tag+"_repeated"] = settings(4, fixed=True)
        else:
            if count == 4:
                variants[tag+"_two"] = settings(2)
            variants[tag+"_none"] = settings(count, "none")
            variants[tag+"_constant"] = settings(count, fixed=True)
    return variants


class Predictor:
    """One graph per conditioning policy, time is an explicit per-sample input."""

    def __init__(self, model, options, device):
        self.model = model
        self.options = options
        self.paths = {k: flow.PairedPath(model, **v) for k, v in options.items()}
        single = {v["single"] for v in options.values()}
        if len(single) != 1:
            raise ValueError("Compare only like channel counts in one run")
        self.single = single.pop()
        self.runners = {}
        self.checked = set()
        for source in {v["source"] for v in options.values()} | {"update"}:
            def call(x, t, *reference, src=source):
                v, d = flow.predict(model, x, t, single=self.single, source=src,
                                    reference=reference[0] if reference else None)
                return dict(velocity=v, descriptor=d)
            self.runners[source] = replay.ExactReplay(call, s.BS, lambda: graph_step.cached_embedding(model, device))

    def apply(self, x, method):
        path = self.paths[method]
        z, first = x, None
        for t, rate in path.sequence:
            level = torch.full((len(x),), t, dtype=torch.long, device=x.device)
            if path.source == "fixed":
                result = self.runners["fixed"](z, level, first) if first is not None else self.runners["update"](z, level)
            else:
                result = self.runners[path.source](z, level)
            if first is None:
                first = result["descriptor"]
            z = (z+rate*result["velocity"]).clamp(0, 1)
        return z, first, result["descriptor"]

    def __call__(self, x):
        images, readings = {}, {}
        for tag, path in self.paths.items():
            z, initial, last = self.apply(x, tag)
            if len(x) not in self.checked:
                direct = path.states(x)
                torch.testing.assert_close((z, initial, last), (direct[-1][0], direct[0][1], direct[-1][1]),
                                           rtol=0, atol=0)
            images[tag] = z
            readings[tag] = (initial, last)
        self.checked.add(len(x))
        return images, readings


def run_name(mode):
    return isolate.name(mode) if mode == "low" else train.name(mode)


def network(spec, mode, device):
    if mode == "low":
        return isolate.load_net(spec, isolate.name("low"), device)
    return train.load_net(spec, mode, device)


def timed(paths, image, device):
    data = []
    for n in (1, s.BS):
        for tag, module in paths.items():
            batch = image[:n]
            for _ in range(2):
                module(batch)
            times = []
            for _ in range(7):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                module(batch)
                torch.cuda.synchronize(device)
                times.append(1000*(time.perf_counter()-start)/n)
            data.append(dict(method=tag, batch=n, enc=len(module.sequence), dec=len(module.sequence),
                             per_image_ms=statistics.median(times), minimum=min(times), maximum=max(times)))
    return data


def code():
    return s.signatures(__file__, train.__file__, flow.__file__, graph_step.__file__, replay.__file__,
                        assess.__file__, val.__file__)


@torch.no_grad()
def development(spec, mode, device):
    model, identity = network(spec, mode, device)
    meta = val.metadata()
    folder = DEST/run_name(mode)
    old, sha = val.previous(spec, device)
    res = s.paths.classifier(spec, device)
    settings = methods(mode, True)
    protocol = dict(model=identity, old=sha, current=spec["classifier"]["sha256"], plan=s.sha(train.PLAN),
                    data=s.json_hash(meta), options=settings, code=code())
    s.paths.write_once(folder/"protocol.json", protocol)
    if (folder/"complete.json").exists():
        done = s.read(folder/"complete.json")
        if (done["protocol"] != s.json_hash(protocol) or done["n"] != 413*3*len(settings)
                or set(done["hashes"]) != {"scores", "items", "estimates", "latency"}
                or any(s.sha(folder/(k+".csv")) != digest for k, digest in done["hashes"].items())):
            raise ValueError("Development archive differs from the original run")
        print("verified saved development panel", mode, flush=True)
        return
    generator = Predictor(model, settings, device)
    read = assess.Scorer(dict(res=res, other=old), device)
    rows, vectors, start = [], [], time.monotonic()
    for j, rt, obs, ids, y, clean, masks in val.groups(meta, spec, device):
        x = obs["x"]
        images, extra = generator(x)
        if j == 0 and rt == "clean":
            s.write_rows(folder/"latency.csv", timed(generator.paths, x, device))
        rows.extend(read(rt, images, x, y, ids, clean, masks))
        for k, (first, last) in extra.items():
            a, b = [res.backbone.fc(t).argmax(1).tolist() for t in (first, last)]
            vectors.extend(dict(sample=sid, label=int(label), route=rt, method=k, first=u, last=v)
                           for sid, label, u, v in zip(ids, y.tolist(), a, b))
    if (len(rows) != len(vectors) or len(rows) != 413*3*len(settings) or max(v["linf"] for v in rows) > 8.001
            or generator.checked != {s.BS, 413 % s.BS}):
        raise ValueError("Unexpected count, incomplete checks or displacement")
    val.summary(rows, folder)
    s.write_rows(folder/"estimates.csv", vectors)
    hashes = {k: s.sha(folder/(k+".csv")) for k in ("scores", "items", "estimates", "latency")}
    s.paths.write_once(folder/"complete.json", dict(protocol=s.json_hash(protocol), hashes=hashes, n=len(rows)))
    print("development", mode, len(rows), round(time.monotonic()-start, 1), flush=True)


def plan(primary):
    if primary != freeze.primary(primary["source"]):
        raise ValueError("Different registered selection")
    reference = freeze.read(freeze.ROOT/"isolate.json")
    if reference["plan"] != s.json_hash(primary):
        raise ValueError("Different reference experiments")
    base = next(entry for entry in reference["models"] if entry["group"] == "iso_low")
    models = [base]
    for mode in flow.MODES:
        run = run_name(mode)
        done = s.read(train.DEST/run/"complete.json")
        if done["step"] != train.STEPS or done["control"] != s.read(isolate.DEST/base["run"]/"complete.json")["protocol"]:
            raise ValueError("Different training controls")
        models.append(dict(group="path_"+mode, scope="all", run=run, mode=mode,
                           parameters=done["parameters"], step=train.STEPS, methods=methods(mode, False)))
    compare = [[key, ref] for entry in models[1:] for key in entry["methods"] for ref in ("iso_low", "integrated")]
    compare.extend([["path_bridge", "path_bridge_one"], ["path_bridge", "path_bridge_fixed"],
                    ["path_bridge_single", "path_bridge"], ["path_bridge_single", "path_single"],
                    ["path_rollout", "path_bridge"]])
    return dict(tag="trajectory", panel=primary["panel"], plan=s.json_hash(primary), registered=s.sha(train.PLAN),
                groups=["foundation", "selected"]+[e["group"] for e in models], models=models, comparisons=compare)


@torch.no_grad()
def generate(spec, entry, device, series):
    group = entry["group"]
    model, identity = network(spec, entry["mode"], device)
    if entry["parameters"] != identity["parameters"] or entry["step"] != identity["step"]:
        raise ValueError("Unexpected trained weights")
    if (frozen.DEST/group/"complete.json").exists():
        existing = frozen.metadata(group)
        if (existing["model"] != dict(network=identity, entry=entry) or existing["code"] != code()
                or existing["routes"] != list(panels.VIEWS) or existing["methods"] != list(entry["methods"])):
            raise ValueError("Different image archive")
        print("verified saved images", group, flush=True)
        return
    generator = Predictor(model, entry["methods"], device)
    meta = dict(network=identity, entry=entry)
    info, data, _ = frozen.initialize(group, spec, entry["methods"], panels.VIEWS, meta, code(), device, series=series)
    start = time.monotonic()
    with frozen.ImageWriter(info) as writer:
        for j in range(0, len(data["ids"]), s.BS):
            sl = slice(j, j+s.BS)
            for rt in panels.VIEWS:
                if s.valid(*frozen.file(info, rt, j)):
                    continue
                x = data["views"][rt][sl].to(device)
                images, vectors = generator(x)
                extra = dict(first=next(iter(vectors.values()))[0].cpu())
                writer.submit(rt, j, data["ids"][sl], images, x, list(images), extra=extra)
            if j % 400 == 0 or j+s.BS >= len(data["ids"]):
                print(group, j, round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    series.submit(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["val", "plan", "export"])
    p.add_argument("modes", nargs="*")
    p.add_argument("--device", choices=["cuda:0"])
    args = p.parse_args()
    modes = args.modes or list(MODES)
    if set(modes)-set(MODES) or len(modes) != len(set(modes)):
        p.error("Unknown or duplicate experiment")
    if args.step != "plan" and not args.device:
        p.error("Select the sole visible CUDA device explicitly")
    if args.step == "val":
        spec = s.setup(args.device)
        for mode in modes:
            development(spec, mode, args.device)
            gc.collect()
            torch.cuda.empty_cache()
    else:
        record = plan(freeze.read(freeze.ROOT/"primary.json"))
        if args.step == "plan":
            freeze.exact(freeze.ROOT/"trajectory.json", record)
            print(record["groups"])
        else:
            if record != freeze.read(freeze.ROOT/"trajectory.json"):
                raise ValueError("Experiment plan changed")
            spec = s.setup(args.device)
            with frozen.ArchiveSeries() as series:
                for entry in record["models"][1:]:
                    if entry["mode"] in modes:
                        generate(spec, entry, args.device, series)
                        gc.collect()
                        torch.cuda.empty_cache()
