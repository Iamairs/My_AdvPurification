"""Generate and freeze all paired development outputs. No independent reader scores enter generation."""
import argparse
import gc
import time
from types import SimpleNamespace

import torch

import bridge_train as train
from bridge_train import s, data, net, path, ROOT, DEST, DEVICE, graph_step
from bridge_data import c, cues
import replay
import validate_effect as stage
from advpur.research.diffpure.semantic_reverse import conditional
from advpur.research.diffpure.shared_restore import replacement

VARIANTS = {"A": ("raw", "ddim", "legacy", "fresh", "base", "base_fit"),
            **{name: (name, name+"_fit") for name in train.MODES},
            "ablation": tuple(k+suffix for k in ("off", "first", "constant", "within", "between", "single", "double")
                              for suffix in ("", "_fit"))}
TICKS = (0, 4, 9, 14, 19)
SECOND = 27132


def file(cfg, j):
    return ROOT/"generated"/cfg["group"]/f"{j:04d}.pt", [s.json_hash(cfg), j]


def metadata(group):
    cfg = s.read(DEST/"generated"/group/"protocol.json")
    done = s.read(DEST/"generated"/group/"complete.json")
    if (cfg["group"] != group or done["protocol"] != s.json_hash(cfg) or cfg["code"]["bridge_generate"] != s.sha(__file__)
            or cfg["variants"] != list(VARIANTS[group]) or len(done["sha256"]) != (413+s.BS-1)//s.BS):
        raise ValueError("Invalid generated development group")
    return cfg, done


def load(cfg, done, j, ids, y):
    p, key = file(cfg, j)
    saved = s.load(p, key)
    if (saved["ids"] != ids or not torch.equal(saved["y"], y)
            or s.read(p.with_suffix(".json"))["sha256"] != done["sha256"][j//s.BS]):
        raise ValueError("Mismatched paired development cases")
    return saved


def collect(spec, identity, model):
    ids, y, cases, eps, _ = c.archive(spec, identity)
    r = stage.fit.fields(cases["clean"]["x"], stage.REFERENCE_SEED)
    extra = stage.fit.fields(cases["clean"]["x"], SECOND)
    swaps = {k: replacement.permutation(y, k, c.SEEDS[0]) for k in ("within", "between")}
    for row in cases.values():
        v = [cues.early(model, row["x"][j:j+s.BS].to(DEVICE), r[j:j+s.BS].to(DEVICE))[1].cpu()
             for j in range(0, len(y), s.BS)]
        row["v_new"] = torch.cat(v)
    identity.update(reference=s.ct.fingerprint([r]), independent=s.ct.fingerprint([extra]), seed=stage.REFERENCE_SEED,
                    extra_seed=SECOND, order=list(cases), swaps={k: s.json_hash(v.tolist()) for k, v in swaps.items()},
                    references={rt: s.ct.fingerprint([d["v_new"]]) for rt, d in cases.items()})
    return ids, y, cases, eps, r, extra, swaps


def make_runner(model):
    def predict(z, t, hint):
        return {"eps": model(z, t, hint).contiguous()}
    return replay.ExactReplay(predict, s.BS, lambda: graph_step.cached_embedding(model, DEVICE))


def base_runner(shared):
    holder = SimpleNamespace(backbone=shared.purifier.model)

    def predict(z, t):
        return {"eps": holder.backbone(z, t)[:, :1].contiguous()}
    return replay.ExactReplay(predict, s.BS, lambda: graph_step.cached_embedding(holder, DEVICE))


class Generate:
    def __init__(self, shared, group, trained):
        self.shared, self.group = shared, group
        self.schedule = path.Schedule(shared.purifier.process)
        self.model = None
        if group == "A":
            self.runner = base_runner(shared)
            self.weights = None
        else:
            mode = "C" if group == "ablation" else group
            cfg = train.info(*trained, mode)
            if s.read(DEST/"train"/mode/"protocol.json") != cfg:
                raise ValueError("Training definition differs from the completed pilot")
            self.model, self.weights = train.load_model(shared.purifier.model, cfg)
            self.runner = make_runner(self.model)

    def generate(self, x, noise, extra, v, swaps, previous, need_check):
        seen = {}

        def keep(k, state, eps, clean):
            if k in TICKS:
                seen[k] = (state, eps, (clean+1)*.5)

        def sample(z, ref=v, policy="all", record=None):
            return self.model.sample(self.schedule, x, z, ref, policy=policy, runner=self.runner, record=record)

        def baseline(z, record=None):
            return self.schedule.run(lambda state, t, k: self.runner(state, t)["eps"], x, z, record)

        if self.group == "A":
            first = baseline(noise, keep)
            last = baseline(-noise)
            if need_check:
                for sign, value in ((1, first), (-1, last)):
                    direct = conditional.reverse(self.shared.purifier, x, sign*noise, 20)
                    torch.testing.assert_close(value, direct, atol=0, rtol=0)
            base = .5*(first+last)
            images = dict(raw=x, ddim=previous["ddim"], legacy=previous["pair"],
                          fresh=self.shared.correct(previous["ddim"], v), base=base, base_fit=self.shared.correct(base, v))
            return images, seen
        if self.group == "ablation":
            uncorrected = {}
            for name in ("off", "first", "constant", "within", "between"):
                ref = swaps.get(name, v)
                policy = name if name in ("off", "first", "constant") else "all"
                uncorrected[name] = .5*(sample(noise, ref, policy)+sample(-noise, ref, policy))
            uncorrected["single"] = sample(noise)
            uncorrected["double"] = .5*(uncorrected["single"]+sample(extra))
        else:
            policy = "constant" if self.group == "B" else "all"
            uncorrected = {self.group: .5*(sample(noise, policy=policy, record=keep)+sample(-noise, policy=policy))}
        # The endpoint control always receives the original query reference, even during swaps.
        return {key+suffix: img if not suffix else self.shared.correct(img, v)
                for key, img in uncorrected.items() for suffix in ("", "_fit")}, seen

    def diagnostic(self, seen, original, v, query, clean):
        """One-step paired error on the positive branch, separate from free trajectories."""
        if self.group in ("A", "ablation"):
            return {}
        out = {}
        hint = self.model.hints(v, "constant" if self.group == "B" else "all")[0]
        for k in TICKS:
            t = self.schedule.grid[k]
            z, eps, x0 = (b.to(DEVICE) for b in original[k])
            a, b = [v.new_full((len(v), 1, 1, 1), value) for value in self.schedule.ab[t]]
            paired, target = path.paired_targets("C", clean, query, a, b, self.schedule.sigma, (z, eps))
            step = torch.full((len(v),), t, dtype=torch.long, device=DEVICE)
            probe = self.runner(paired, step, hint)["eps"]
            _, estimate = self.schedule.advance(paired, probe, k)
            rms = lambda x: 255*x.flatten(1).square().mean(1).sqrt()
            out[k] = torch.stack([(probe-target).square().flatten(1).mean(1), rms((estimate+1)*.5-x0),
                                  rms(seen[k][2]-x0), rms(seen[k][2]-clean), rms((seen[k][0]-paired)*.5)], 1).cpu()
        return out


def settings(group, owner, identity):
    parent = s.json_hash(metadata("A")[0]) if group != "A" else None
    return dict(group=group, variants=list(VARIANTS[group]), validation=identity, weights=owner.weights,
                same_noise=parent, grid=owner.schedule.grid, taps=list(TICKS), seed_swap=c.SEEDS[0],
                correct=dict(reference="query", steps=10, strength=.6), pre_correct=True, n=413,
                code=s.signatures(__file__, train.__file__, net.__file__, path.__file__, data.__file__,
                                  c.__file__, cues.__file__, replay.__file__, graph_step.__file__, replacement.__file__))


def read_batch(shared, job, pack, j, parent):
    ids, y, cases, eps, r, extra, swaps = pack
    sl = slice(j, j+s.BS)
    noise, other = eps[sl].to(DEVICE), extra[sl].to(DEVICE)
    clean = cases["clean"]["x"][sl].to(DEVICE)
    result = dict(ids=ids[sl], y=y[sl].clone(), images={}, diagnostics={}, taps={}, reference={})
    check = j == 0 or j+s.BS >= len(ids)
    if parent:
        original = load(*parent, j, ids[sl], y[sl])["teacher"]
    for rt, row in cases.items():
        x, v = row["x"][sl].to(DEVICE), row["v_new"][sl].to(DEVICE)
        previous = {k: row[k][sl].to(DEVICE) for k in ("pair", "ddim")}
        replacement_v = {key: row["v_new"][idx[sl]].to(DEVICE) for key, idx in swaps.items()}
        images, taps = job.generate(x, noise, other, v, replacement_v, previous, check)
        if list(images) != list(VARIANTS[job.group]):
            raise ValueError(f"Incorrect outputs for {job.group}")
        if check and job.group in train.MODES:
            mode = "constant" if job.group == "B" else "all"
            direct = net.purify(shared, job.model, x, noise, r[sl].to(DEVICE), policy=mode)
            torch.testing.assert_close(images[job.group], direct, rtol=0, atol=0)
        if job.group == "A" and rt == "clean":
            result["teacher"] = {k: tuple(z.cpu() for z in values) for k, values in taps.items()}
        if job.group in train.MODES:
            result["diagnostics"][rt] = job.diagnostic(taps, original, v, x, clean)
        if taps:
            result["taps"][rt] = {k: values[2].cpu() for k, values in taps.items()}
        predictions = dict(own=v, legacy=row["v"][sl].to(DEVICE), **replacement_v)
        result["reference"][rt] = {k: shared.classifier.backbone.fc(u).argmax(1).cpu() for k, u in predictions.items()}
        values = torch.cat(list(images.values()))
        if not torch.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError("Invalid generated development image")
        result["images"][rt] = {k: z.cpu() for k, z in images.items()}
    return result


@torch.no_grad()
def run(args):
    spec, shared, _, identity = c.init()
    trained = data.verify(spec, identity["model"], full=False)
    pack = collect(spec, identity, shared)
    for group in args.groups:
        start = time.monotonic()
        parent = metadata("A") if group != "A" else None
        job = Generate(shared, group, trained)
        cfg = settings(group, job, identity)
        dest = DEST/"generated"/group
        if not args.smoke:
            s.paths.write_once(dest/"protocol.json", cfg)
        hashes = []
        for j in range(0, len(pack[0]), s.BS):
            f, key = file(cfg, j)
            if args.smoke or not s.valid(f, key):
                output = read_batch(shared, job, pack, j, parent)
                if args.smoke:
                    print("smoke", group, s.gpu_memory(DEVICE), "MiB", flush=True)
                    break
                s.save(f, output, key)
            hashes.append(s.read(f.with_suffix(".json"))["sha256"])
            if j % 100 == 0 or j+s.BS >= 413:
                print("generated", group, min(j+s.BS, 413), round(time.monotonic()-start, 1),
                      s.gpu_memory(DEVICE), flush=True)
        if s.ct.fingerprint(shared.purifier.model.parameters()) != identity["model"]["ema"]:
            raise ValueError("Observer weights changed during sampling")
        if not args.smoke:
            s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(cfg), sha256=hashes))
        del job
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
