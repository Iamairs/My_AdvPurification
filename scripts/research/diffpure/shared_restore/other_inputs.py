"""Generate and score out-of-cohort and smaller-corruption cases with frozen parameters."""
import argparse
import gc
import time

import torch

import study as s
import panels
import secondary
import replay
import prior_replay
import generate_joint
import publish_fidelity
import foundation
import representation as rep
import benchmark
from advpur.research.diffpure.shared_restore import bias, calibration, cues, guided, structure
from advpur.research.diffpure.reference_mechanism import image_measures as im

DEST = s.DOC/"generalization"
ROOT = s.ROOT/"generalization"
BASE = ("raw", "spatial", "agree", "balanced", "short")


class External:
    def __init__(self, spec, device):
        self.paths = foundation.Paths(spec, device)
        self.net = self.paths.model.classifier
        self.prior = prior_replay.Prior(self.paths.model, device)
        self.low = replay.ExactReplay(self.correct, s.BS)
        self.verified = set()

    def correct(self, x, u, v, low, a, b):
        f = cues.fields(self.paths.model, x, observed=(u, v), lows=(a, b))
        z = self.paths.heads["all"](x, f)
        start = bias.expand(x, z, **foundation.GUARD)
        return dict(raw=x, spatial=z, agree=calibration.iterate(self.net, x, z, v),
                    balanced=bias.resolve(self.net, x, start, v, strength=1.5, steps=6),
                    short=guided.corrected(self.net, x, guided.low_start(x, low, 1.), v))

    def __call__(self, x, eps):
        u, v = cues.early(self.paths.model, x, eps)
        images = self.low(x, u, v, *(self.prior.low(x, k) for k in (8, 16, 48)))
        if len(x) not in self.verified:
            for k in BASE:
                target = x if k == "raw" else self.paths.deployed(k)(x, eps)
                torch.testing.assert_close(images[k], target, rtol=0, atol=0)
            self.verified.add(len(x))
        return images, {}


def stamp(info, group, route, j):
    return ROOT/info["tag"]/info["name"]/group/route/f"{j:04d}.pt", [s.json_hash(info), group, route, j]


def config(spec, plan, name, device):
    data, meta = secondary.read(name)
    if (s.json_hash(data["ids"]) != meta["ids"] or s.json_hash(data["y"].tolist()) != meta["labels"]
            or len(set(data["ids"])) != meta["n"] or list(data["views"]) != meta["routes"]):
        raise ValueError("Nonmatching input protocol")
    seed = 772 if name == "half" else 775
    rng = torch.Generator(device=device).manual_seed(seed)
    field = torch.cat([torch.randn(z.shape, generator=rng, device=device).cpu() for z in data["clean"].split(s.BS)])
    if name == "half" and s.ct.fingerprint([field]) != s.read(s.DOC/"shared_test.json")["noise"]:
        raise ValueError("Unmatched strength-control noise")
    entries = {}
    keep = plan["secondary"]
    groups = {"foundation": list(BASE)}
    for entry in plan["models"]:
        selected = {k: v for k, v in entry["methods"].items() if k in keep}
        if selected:
            if any(v["source"] == "shuffle" for v in selected.values()):
                raise ValueError("No replacement references in transfer test")
            key = entry["group"]
            entries[key] = dict(entry, methods=selected)
            groups[key] = list(selected)
    if sorted(k for group in entries.values() for k in group["methods"]) != sorted(keep):
        raise ValueError("Missing out-of-cohort model")
    info = dict(name=name, ids=meta["ids"], tag=plan["tag"], inputs=s.json_hash(meta), plan=s.json_hash(plan),
                methods=groups, base=foundation.metadata(), seed=seed, field=s.ct.fingerprint([field]),
                readers=s.json_hash(s.read(panels.DEST/"protocol.json")), batch=s.BS,
                code=s.signatures(__file__, prior_replay.__file__, generate_joint.__file__, rep.__file__,
                                  benchmark.__file__, publish_fidelity.__file__, replay.__file__, im.__file__, structure.__file__))
    s.paths.write_once(DEST/info["tag"]/name/"protocol.json", info)
    return data, field, entries, info


@torch.no_grad()
def produce(spec, device, data, field, entries, info, group):
    if group == "foundation":
        runner = External(spec, device)
    else:
        entry = entries[group]
        net, _ = publish_fidelity.load(spec, entry, device)
        runner = generate_joint.Generator(net, entry["methods"], device)
    started = time.monotonic()
    for rt, images in data["views"].items():
        for j in range(0, len(field), s.BS):
            path, key = stamp(info, group, rt, j)
            if s.valid(path, key):
                continue
            sl = slice(j, j+s.BS)
            x, eps = images[sl].to(device), field[sl].to(device)
            generated, _ = runner(x, eps)
            if list(generated) != info["methods"][group]:
                raise ValueError("Invalid secondary method list")
            if group != "foundation" and not j:
                for k, opt in entry["methods"].items():
                    torch.testing.assert_close(generated[k], generate_joint.deployed(net, opt)(x, eps), rtol=0, atol=0)
            for k, img in generated.items():
                if not torch.isfinite(img).all() or img.min() < 0 or img.max() > 1:
                    raise ValueError("Invalid secondary output image")
                if k != "short" and float((img-x).abs().max()) > 8/255+2e-6:
                    raise ValueError("Broken displacement limit")
            s.save(path, dict(ids=data["ids"][sl], images={k: v.contiguous().cpu() for k, v in generated.items()}), key)
        print(info["name"], group, rt, round(time.monotonic()-started, 1), flush=True)


def read_all(info, route, j, ids):
    joined = {}
    for group, methods in info["methods"].items():
        packet = s.load(*stamp(info, group, route, j))
        if (packet["ids"] != ids or list(packet["images"]) != methods
                or joined.keys() & packet["images"].keys()):
            raise ValueError("Unmatched outputs")
        joined.update(packet["images"])
    return joined


@torch.no_grad()
def evaluate(spec, device, data, field, entries, info):
    nets = {k: panels.network(spec, k, device) for k in rep.NAMES}
    y = data["y"].to(device)
    clean = data["clean"].to(device)
    gallery = {k: torch.cat([rep.readout(net, x)[1] for x in clean.split(s.BS)]) for k, net in nets.items()}
    if info["name"] == "half":
        primary = rep.gallery(device)
        for k in nets:
            torch.testing.assert_close(gallery[k], primary[k], rtol=0, atol=0)
    runner = replay.ExactReplay(lambda *args: rep.evaluate(nets, gallery, *args), s.BS)
    dest = DEST/info["tag"]/info["name"]
    checks = {}
    start = time.monotonic()
    for rt, observed in data["views"].items():
        output = []
        for j in range(0, len(field), s.BS):
            sl = slice(j, j+s.BS)
            ids = data["ids"][sl]
            path, key = stamp(info, "metrics", rt, j)
            if not s.valid(path, key):
                rows = []
                index = torch.arange(j, j+len(ids), device=device)
                labels, mask = rep.matches(y, index)
                x = observed[sl].to(device)
                for method, image in read_all(info, rt, j, ids).items():
                    z = image.to(device)
                    stats = dict(**im.measures(z, clean[sl]), displacement=structure.spread(z-x),
                                 linf=(z-x).abs().flatten(1).amax(1)*255,
                                 **runner(z, labels, index, mask))
                    rows.extend(benchmark.to_records(rt, method, ids, data["y"][sl], stats))
                s.save(path, rows, key)
            output.extend(s.load(path, key))
        if len(output) != sum(map(len, info["methods"].values()))*len(field):
            raise ValueError("Incorrect result count")
        file = dest/(rt+".csv")
        s.write_rows(file, output)
        checks[rt] = s.sha(file)
        print(info["name"], rt, len(output), round(time.monotonic()-start, 1), flush=True)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), n=len(field), hashes=checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=["cuda:0"])
    p.add_argument("plan")
    p.add_argument("names", nargs="+", choices=["half", "vehicle"])
    p.add_argument("--stage", choices=["generate", "assess", "both"], default="both")
    args = p.parse_args()
    settings = s.setup(args.device)
    ref = s.read(s.paths.ROOT/args.plan)
    for name in args.names:
        state = config(settings, ref, name, args.device)
        if args.stage != "assess":
            for group in state[-1]["methods"]:
                produce(settings, args.device, *state, group)
                gc.collect()
                torch.cuda.empty_cache()
        if args.stage != "generate":
            evaluate(settings, args.device, *state)
