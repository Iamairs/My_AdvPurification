"""Generate fixed one-backbone images. Model inference gets no labels, classifiers or retrieved features."""
import argparse
import time

import torch

import study as s
import train_joint as train
import graph_step
import frozen
import panels
import replay
from advpur.research.diffpure.shared_restore import bias, joint, refinement, replacement


def load(spec, entry, device):
    if entry["run"].startswith("signal_"):
        import train_signal as recipe
    else:
        recipe = train
    network, weights = recipe.load_net(spec, entry["run"], device, entry.get("step", recipe.STEPS))
    if weights["parameters"] != entry["parameters"]:
        raise ValueError("Unexpected integrated weights")
    return network, weights


def validate(model, options):
    names = {config["source"] for config in options.values()}
    allowed = {"pair", "single", "shuffle", "off", "self", "mean"} if model.feedback else {"off"}
    if not names or not names.issubset(allowed):
        raise ValueError("Unknown observation type")
    for opt in options.values():
        if set(opt)-{"source", "adjust"}:
            raise ValueError("Unrecognised postprocessing option")
    return names


def deployed(model, config):
    source = {"pair": "early", "single": "early", "self": "self", "off": "none"}[config["source"]]
    return refinement.IntegratedRestore(model, paired=config["source"] != "single", source=source,
                                        **config.get("adjust", {}))


class Generator:
    """One encoder, one decoder. Observation reuse is confined to the same image and condition."""

    def __init__(self, model, options, device):
        self.model, self.options = model, options
        self.names = validate(model, options)
        ctx = lambda: graph_step.cached_embedding(model, device)
        self.high = replay.ExactReplay(self.observe, s.BS, ctx)
        self.low = replay.ExactReplay(self.conditional, s.BS, ctx)
        self.off = replay.ExactReplay(lambda x: self.estimate(x, "none"), s.BS, ctx)
        self.current = replay.ExactReplay(lambda x: self.estimate(x, "self"), s.BS, ctx)

    def estimate(self, x, source):
        z, v = self.model.estimate(x, source=source)
        return dict(image=z, low=v)

    def observe(self, x, noise):
        plus = self.model.observe(x, noise)
        minus = self.model.observe(x, -noise)
        return dict(pair=.5*(plus+minus), single=plus)

    def conditional(self, x, hint):
        z, low = self.model.estimate(x, hint)
        return dict(image=z, low=low)

    def __call__(self, x, eps, alternative=None):
        needed = self.names
        readings = self.high(x, eps) if needed & {"pair", "single"} else {}
        if "shuffle" in needed:
            readings["shuffle"] = self.high(*alternative)["pair"]
        if "mean" in needed:
            readings["mean"] = self.model.center[None].expand(len(x), -1).contiguous()
        values = {}
        for src in sorted(needed):
            if src == "self":
                output = self.current(x)
            elif src == "off":
                output = self.off(x)
            else:
                output = self.low(x, readings[src])
            values[src] = output["image"]
            if self.model.feedback:
                readings["low"] = output["low"]
        images = {k: refinement.correct(x, values[v["source"]], **v.get("adjust", {}))
                  for k, v in self.options.items()}
        return images, {k: v.cpu() for k, v in readings.items() if k in ("pair", "single", "low")}


@torch.no_grad()
def main(spec, entry, device):
    group, methods = entry["group"], entry["methods"]
    model, identity = load(spec, entry, device)
    gen = Generator(model, methods, device)
    routes = {"all": panels.VIEWS, "original": s.TEST}[entry["scope"]]
    model_meta = dict(network=identity, entry=entry, input="image_and_noise")
    code = s.signatures(__file__, train.__file__, joint.__file__, graph_step.__file__, replay.__file__,
                        refinement.__file__, bias.__file__, replacement.__file__)
    info, data, field = frozen.initialize(group, spec, methods, routes, model_meta, code, device)
    perm = None
    if "shuffle" in gen.names:
        perm = replacement.permutation(torch.zeros(len(field), dtype=torch.long), "random")
        s.paths.write_once(frozen.DEST/group/"permutation.json",
                           dict(sha256=s.json_hash(perm.tolist()), seed=260917, labels_used=False))
    started = time.monotonic()
    for j in range(0, len(field), s.BS):
        sl = slice(j, j+s.BS)
        eps = field[sl].to(device)
        for rt in routes:
            if s.valid(*frozen.file(info, rt, j)):
                continue
            x = data["views"][rt][sl].to(device)
            alt = (data["views"][rt][perm[sl]].to(device), field[perm[sl]].to(device)) if perm is not None else None
            images, features = gen(x, eps, alt)
            if j == 0:
                for name, cfg in methods.items():
                    if cfg["source"] not in ("shuffle", "mean"):
                        torch.testing.assert_close(images[name], deployed(model, cfg)(x, eps), rtol=0, atol=0)
            if any(float((z-x).abs().max()) > 8/255+2e-6 for z in images.values()):
                raise ValueError("Displacement outside claim")
            frozen.save(info, rt, j, data["ids"][sl], images, extra=features)
        if j % 400 == 0 or j+s.BS >= len(field):
            print(group, j, round(time.monotonic()-started, 1), s.gpu_memory(device), flush=True)
    frozen.finish(info, data)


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
    for item in entries:
        if item["group"] in selected:
            main(settings, item, args.device)
