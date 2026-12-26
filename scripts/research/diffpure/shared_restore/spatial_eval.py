"""Only the two training teachers are used for development. Export eight fixed test outputs."""
import argparse
import gc
import statistics
import time

import torch
from torch.nn import functional as F

import assess_fidelity as assess
import diagnostics as val
import freeze
import frozen
import graph_step
import panels
import replay
import study as s
import train_spatial as train
from advpur.research.diffpure.shared_restore import spatial


DEST = s.DOC/"spatial_decoder_val"
REGISTERED = freeze.ROOT/"spatial_decoder.json"


def methods(mode, dev=False):
    if mode not in spatial.MODES:
        raise ValueError("Unknown input to the decoder")
    tag = "grid_"+mode
    options = {tag: "aligned"}
    if dev and mode in ("high", "low", "delta"):
        options.update({tag+"_"+k: k for k in ("off", "mean", "roll")})
    elif mode == "delta":
        options.update({tag+"_"+k: k for k in ("off", "roll")})
    return options


def compare(dev=False):
    pairs = [("supervise", "continue"), ("low", "supervise"), ("high", "supervise"), ("high", "low")]
    pairs += [("delta", k) for k in ("supervise", "low", "high", "mean")]
    pairs = [["grid_"+a, "grid_"+b] for a, b in pairs]
    for mode in spatial.MODES:
        options = list(methods(mode, dev))
        pairs.append([options[0], "integrated"])
        pairs.extend([[options[0], key] for key in options[1:]])
    return pairs


def code():
    return s.signatures(__file__, train.__file__, spatial.__file__, graph_step.__file__, replay.__file__,
                        assess.__file__, val.__file__, frozen.__file__)


def plan():
    primary = freeze.read(freeze.ROOT/"primary.json")
    if primary != freeze.primary(primary["source"]) or primary["choices"]["primary"]["model"] != train.PARENT:
        raise ValueError("Different registered selection")
    models, shared = [], set()
    for mode in spatial.MODES:
        run = train.name(mode)
        folder = train.DEST/run
        cfg, done, graph = [s.read(folder/(k+".json")) for k in ("protocol", "complete", "engine")]
        if (done["step"] != train.STEPS or done["protocol"] != s.json_hash(cfg)
                or cfg["plan"] != s.sha(train.PLAN) or graph["protocol"] != done["protocol"]
                or not graph["initialized_identically"] or any(v["max_abs"] for v in graph["checks"])
                or done["trace"] != s.sha(folder/"trace.csv") or done["engine"] != s.sha(folder/"engine.json")):
            raise ValueError("Invalid training archive")
        shared.add((graph["draws"], done["initial"], done["targets"], done["frozen"]))
        models.append(dict(group="grid_"+mode, scope="all", run=run, mode=mode, parameters=done["parameters"],
                           step=train.STEPS, methods=methods(mode)))
    if len(shared) != 1 or sum(len(entry["methods"]) for entry in models) != 8:
        raise ValueError("Different initial weights, pairing or frozen features")
    return dict(tag="spatial_decoder", panel=primary["panel"], plan=s.json_hash(primary),
                registered=s.sha(train.PLAN), groups=["foundation", "selected"]+[e["group"] for e in models],
                models=models, comparisons=compare())


class Generator:
    """One encoder context, identical descriptors, and independent decodes for diagnostic controls."""
    def __init__(self, model, options, device):
        self.model, self.options = model, options
        self.checked = set()
        self.run = replay.ExactReplay(self.forward, s.BS, lambda: graph_step.cached_embedding(model, device))

    def forward(self, x, field):
        context = self.model.observe(x, field)
        values = {k: self.model.decode(x, context, action) for k, action in self.options.items()}
        return dict(**values, vector=context[2], low=context[3], high=context[4])

    def __call__(self, x, field):
        packet = self.run(x, field)
        images = {k: packet.pop(k) for k in self.options}
        if len(x) not in self.checked:
            for tag, action in self.options.items():
                direct = self.model(x, field, action=action)
                torch.testing.assert_close(direct, images[tag], atol=0, rtol=0)
            self.checked.add(len(x))
        return images, packet


def cost(model, x, field):
    rows = []
    for n in (1, s.BS):
        a, b = x[:n], field[:n]
        for _ in range(3):
            model(a, b)
        elapsed = []
        for _ in range(9):
            torch.cuda.synchronize(x.device)
            start = time.perf_counter()
            model(a, b)
            torch.cuda.synchronize(x.device)
            elapsed.append(1000*(time.perf_counter()-start)/n)
        rows.append(dict(batch=n, encoder=3, decoder=1, ms=statistics.median(elapsed),
                         low=min(elapsed), high=max(elapsed)))
    return rows


def cosine(u, v):
    return F.cosine_similarity(u.flatten(1), v.flatten(1), dim=1)


def diagnostics(net, images, x, clean, readings, ids, y, route):
    reference, _ = spatial.representation(net, clean)
    initial, _ = spatial.representation(net, x)
    guess = net.backbone.fc(readings["vector"]).argmax(1)
    original = next(iter(images.values()))
    metrics = {}
    for name, z in images.items():
        local, _ = spatial.representation(net, z)
        metrics[name] = dict(input_grid=cosine(initial, reference), output_grid=cosine(local, reference),
                             low_grid=cosine(readings["low"], reference), high_grid=cosine(readings["high"], reference),
                             high_output=cosine(local, readings["high"]), low_output=cosine(local, readings["low"]),
                             difference=(z-original).square().flatten(1).mean(1).sqrt()*255)
    rows = []
    for name, values in metrics.items():
        columns = torch.stack(list(values.values()), 1).tolist()
        for sid, label, predicted, data in zip(ids, y.tolist(), guess.tolist(), columns):
            rows.append(dict(route=route, method=name, sample=sid, label=label, predicted=predicted,
                             **{k: round(v, 8) for k, v in zip(values, data)}))
    return rows


@torch.no_grad()
def development(spec, mode, device):
    model, identity = train.load_net(spec, mode, device)
    folder = DEST/train.name(mode)
    old, sha = val.previous(spec, device)
    current = s.paths.classifier(spec, device)
    meta = val.metadata()
    samples, _ = train.first.data.paired(spec, "val")
    fields = train.first.data.noise(samples, "val", device)
    if s.ct.fingerprint([fields]) != train.first.data.metadata("val")["field"]:
        raise ValueError("Changed development field")
    variants = methods(mode, True)
    protocol = dict(model=identity, old=sha, current=spec["classifier"]["sha256"], plan=s.sha(train.PLAN),
                    data=s.json_hash(meta), options=variants, code=code())
    s.paths.write_once(folder/"protocol.json", protocol)
    expected = 413*3*len(variants)
    files = ("scores", "items", "features", "latency")
    if (folder/"complete.json").exists():
        done = s.read(folder/"complete.json")
        if (done["protocol"] != s.json_hash(protocol) or done["n"] != expected
                or done["hashes"] != {k: s.sha(folder/(k+".csv")) for k in files}):
            raise ValueError("Incomplete development archive")
        print("verified saved development panel", mode, flush=True)
        return
    generator = Generator(model, variants, device)
    read = assess.Scorer(dict(res=current, other=old), device)
    rows, features, start = [], [], time.monotonic()
    for j, rt, obs, ids, y, clean, masks in val.groups(meta, spec, device):
        x = obs["x"]
        field = fields[j:j+s.BS].to(device)
        if ids != samples["ids"][j:j+s.BS]:
            raise ValueError("Mismatched fields")
        images, extra = generator(x, field)
        if j == 0 and rt == "clean":
            s.write_rows(folder/"latency.csv", cost(model, x, field))
        rows.extend(read(rt, images, x, y, ids, clean, masks))
        features.extend(diagnostics(current, images, x, clean, extra, ids, y, rt))
    if (len(rows) != len(features) or len(rows) != expected or max(v["linf"] for v in rows) > 8.001
            or generator.checked != {s.BS, 413 % s.BS}):
        raise ValueError("Incomplete checks or over budget")
    val.summary(rows, folder)
    s.write_rows(folder/"features.csv", features)
    hashes = {k: s.sha(folder/(k+".csv")) for k in files}
    s.paths.write_once(folder/"complete.json", dict(protocol=s.json_hash(protocol), hashes=hashes, n=len(rows)))
    print("development", mode, len(rows), round(time.monotonic()-start, 1), flush=True)


@torch.no_grad()
def export(spec, entry, device, series):
    group = entry["group"]
    model, identity = train.load_net(spec, entry["mode"], device)
    if entry["parameters"] != identity["parameters"] or entry["step"] != identity["step"]:
        raise ValueError("Unexpected trained weights")
    meta = dict(network=identity, entry=entry)
    if (frozen.DEST/group/"complete.json").exists():
        existing = frozen.metadata(group)
        if (existing["model"] != meta or existing["code"] != code()
                or existing["routes"] != list(panels.VIEWS) or existing["methods"] != list(entry["methods"])):
            raise ValueError("Different image archive")
        print("verified saved images", group, flush=True)
        return
    generator = Generator(model, entry["methods"], device)
    info, data, field = frozen.initialize(group, spec, entry["methods"], panels.VIEWS, meta, code(), device, series=series)
    start = time.monotonic()
    with frozen.ImageWriter(info) as writer:
        for j in range(0, len(data["ids"]), s.BS):
            sl = slice(j, j+s.BS)
            eps = field[sl].to(device)
            for rt in panels.VIEWS:
                if s.valid(*frozen.file(info, rt, j)):
                    continue
                x = data["views"][rt][sl].to(device)
                images, _ = generator(x, eps)
                writer.submit(rt, j, data["ids"][sl], images, x, list(images))
            if j % 400 == 0 or j+s.BS >= len(data["ids"]):
                print(group, j, round(time.monotonic()-start, 1), s.gpu_memory(device), flush=True)
    series.submit(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["val", "plan", "export"])
    p.add_argument("modes", nargs="*")
    p.add_argument("--device", choices=["cuda:0"])
    args = p.parse_args()
    modes = args.modes or list(spatial.MODES)
    if set(modes)-set(spatial.MODES) or len(modes) != len(set(modes)):
        p.error("Unknown or duplicate spatial model")
    if args.step != "plan" and not args.device:
        p.error("Select the sole visible CUDA device explicitly")
    if args.step == "val":
        spec = s.setup(args.device)
        for mode in modes:
            development(spec, mode, args.device)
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
            for entry in record["models"]:
                if entry["mode"] in modes:
                    export(spec, entry, args.device, series)
                    gc.collect()
                    torch.cuda.empty_cache()
