"""Paired interventions in training amplitude, locked before testing either existing input strength."""
import argparse
import gc
import time

import torch

import benchmark
import fast_measure
import freeze
import frozen
import panels
import replay
import secondary
import stream_score
import study as s
import train_amplitude as train
import translation_eval as tr


CONTROL = train.CONTROL
MODES = (CONTROL, *train.amp.MODES)
ROUTES = ("clean", "pgd", "old", "pgd_half", "old_half")
OFFSETS = tr.OFFSETS["test"]
DEST = s.DOC/"amplitude_val"
HALF = s.DOC/"amplitude_half"
ROOT = s.ROOT/"amplitude_half"
REGISTERED = freeze.ROOT/"amplitude.json"


def name(mode):
    if mode not in MODES:
        raise ValueError("Unknown amplitude condition")
    return tr.tag(mode) if mode == CONTROL else "amp_"+mode


def pairs():
    return [[name(k), name(CONTROL)] for k in train.amp.MODES]+[
        [name("both"), name(k)] for k in ("mixed", "interval")]


def network(spec, mode, device):
    if mode == CONTROL:
        return tr.network(spec, mode, device)
    return train.load_net(spec, mode, device)


def code():
    return s.signatures(__file__, train.__file__, train.amp.__file__, tr.__file__, replay.__file__,
                        frozen.__file__, fast_measure.__file__, benchmark.__file__, tr.val.__file__,
                        stream_score.__file__, secondary.__file__, tr.structure.__file__)


def plan():
    primary = freeze.read(freeze.ROOT/"primary.json")
    translation = freeze.read(tr.REGISTERED)
    if translation != tr.plan() or primary != freeze.primary(primary["source"]):
        raise ValueError("Change to original study")
    control = next(e for e in translation["models"] if e["group"] == name(CONTROL))
    prev = train.baseline.DEST/control["run"]
    reference, control_engine = [s.read(prev/(k+".json")) for k in ("complete", "engine")]
    entries = [control]
    for mode in train.amp.MODES:
        run = train.name(mode)
        folder = train.DEST/run
        cfg, done, graph = [s.read(folder/(k+".json")) for k in ("protocol", "complete", "engine")]
        if (cfg["mode"] != mode or cfg["plan"] != s.sha(train.PLAN) or done["step"] != train.STEPS
                or done["protocol"] != s.json_hash(cfg) or graph["protocol"] != done["protocol"]
                or cfg["objective"]["amplitude"] != train.amp.settings(mode)
                or done["scales"] != s.ct.fingerprint([train.amp.scales(mode, train.STEPS)])
                or cfg["base_shift"] != reference["protocol"] or done["base_shift"] != cfg["base_shift"]
                or graph["draws"] != control_engine["draws"] or graph["checks"] != control_engine["checks"]
                or any(done[k] != reference[k] for k in ("initial", "count", "targets", "shifts", "layers"))
                or done["trace"] != s.sha(folder/"trace.csv") or done["engine"] != s.sha(folder/"engine.json")):
            raise ValueError(f"Unmatched training controls for {mode}")
        group = name(mode)
        entries.append(dict(group=group, scope="all", run=run, mode=mode, parameters=done["parameters"],
                            step=train.STEPS, methods={group: dict(source="self", periodic=True)}))
    return dict(tag="amplitude", plan=s.json_hash(primary), panel=primary["panel"],
                half=s.json_hash(s.read(secondary.DEST/"half.json")), translation=s.json_hash(translation),
                groups=["foundation", "selected"]+[e["group"] for e in entries], registered=s.sha(train.PLAN),
                models=entries, comparisons=pairs())


def validation_data(spec, device):
    for j, rt, obs, ids, y, clean, masks in tr.val.groups(tr.val.metadata(), spec, device):
        x = obs["x"]
        yield j, rt, x, ids, y, clean, masks
        if rt != "clean":
            yield j, rt+"_half", clean+.5*(x-clean), ids, y, clean, masks


@torch.no_grad()
def development(spec, device, mode):
    group = name(mode)
    model, identity = network(spec, mode, device)
    old, digest = tr.val.previous(spec, device)
    nets = dict(res=s.paths.classifier(spec, device), other=old)
    info = dict(model=identity, method=group, current=spec["classifier"]["sha256"], old=digest,
                source=s.json_hash(tr.val.metadata()), offsets=[list(v) for v in OFFSETS],
                routes=list(ROUTES), code=code(), plan=s.sha(train.PLAN), n=413)
    dest = DEST/group
    s.paths.write_once(dest/"protocol.json", info)
    expected = (1+len(OFFSETS))*len(ROUTES)*info["n"]
    if (dest/"complete.json").exists():
        done = s.read(dest/"complete.json")
        if (done["protocol"] != s.json_hash(info) or done["items"] != s.sha(dest/"items.csv")
                or done["count"] != expected):
            raise ValueError("Unmatched development archive")
        print("verified", group, flush=True)
        return
    generate = tr.Generator(model, mode, device)
    score = replay.ExactReplay(lambda *args: tr.score(nets, *args), s.BS)
    measure = fast_measure.FixedMeasures(device)
    rows = []
    start = time.monotonic()
    for j, rt, x, ids, y, clean, masks in validation_data(spec, device):
        base, descriptor = generate(x)
        unmodified = dict(**measure(x, clean, x, *masks), **score(x, descriptor, y),
                          rms=x.new_zeros(len(x)), linf=x.new_zeros(len(x)))
        unmodified.pop("semantic")
        original = benchmark.to_records(rt, "raw", ids, y.cpu(), unmodified)
        rows.extend(dict(r, semantic="", dy=0, dx=0) for r in original)
        for shift in OFFSETS:
            z, v = (base, descriptor) if shift == (0, 0) else tr.moved(generate, x, shift)
            stats = dict(**measure(z, clean, x, *masks), **score(z, v, y), rms=tr.structure.spread(z-base),
                         linf=(z-x).abs().flatten(1).amax(1)*255)
            group_rows = benchmark.to_records(rt, group, ids, y.cpu(), stats)
            rows.extend(dict(r, dy=shift[0], dx=shift[1]) for r in group_rows)
        if j % 200 == 0 and rt == "clean":
            print(group, j, round(time.monotonic()-start, 1), flush=True)
    if (len(rows) != expected or generate.checked != {s.BS, 413 % s.BS}
            or max(r["linf"] for r in rows) > 8.001):
        raise ValueError("Invalid development results")
    s.write_rows(dest/"items.csv", rows)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), items=s.sha(dest/"items.csv"),
                       count=expected))


@torch.no_grad()
def export(spec, device, entry, series):
    group = entry["group"]
    model, identity = network(spec, entry["mode"], device)
    if entry["parameters"] != identity["parameters"] or entry["step"] != identity["step"]:
        raise ValueError("Unexpected checkpoint")
    metadata = dict(network=identity, entry=entry)
    if (frozen.DEST/group/"complete.json").exists():
        old = frozen.metadata(group)
        if (old["model"] != metadata or old["code"] != code() or old["routes"] != list(panels.VIEWS)
                or old["methods"] != [group]):
            raise ValueError("Different image archive")
        return
    generate = tr.Generator(model, entry["mode"], device)
    info, data, _ = frozen.initialize(group, spec, [group], panels.VIEWS, metadata, code(), device, series=series)
    start = time.monotonic()
    with frozen.ImageWriter(info) as writer:
        for j in range(0, len(data["ids"]), s.BS):
            sl = slice(j, j+s.BS)
            for rt in panels.VIEWS:
                if s.valid(*frozen.file(info, rt, j)):
                    continue
                x = data["views"][rt][sl].to(device)
                image, desc = generate(x)
                writer.submit(rt, j, data["ids"][sl], {group: image}, x, [group], extra=dict(low=desc.cpu()))
            if j % 500 == 0:
                print(group, j, round(time.monotonic()-start, 1), flush=True)
    series.submit(info)


def half_file(meta, rt, j):
    return ROOT/meta["method"]/rt/f"{j:04d}.pt", [s.json_hash(meta), rt, j]


def half_inputs(record):
    data, meta = secondary.read("half")
    if (record["half"] != s.json_hash(meta) or meta["ids"] != s.json_hash(data["ids"])
            or meta["labels"] != s.json_hash(data["y"].tolist()) or len(set(data["ids"])) != 2425
            or list(data["views"]) != meta["routes"]
            or meta["routes"] != [rt.replace("8_", "4_") for rt in panels.VIEWS[1:]]):
        raise ValueError("Invalid smaller-strength inputs")
    return data


@torch.no_grad()
def export_half(spec, device, record):
    data = half_inputs(record)
    for entry in record["models"]:
        group = entry["group"]
        model, identity = network(spec, entry["mode"], device)
        if entry["parameters"] != identity["parameters"] or entry["step"] != identity["step"]:
            raise ValueError("Weights differ across strengths")
        info = dict(method=group, network=identity, experiment=s.json_hash(record),
                    ids=s.json_hash(data["ids"]), routes=list(data["views"]), code=code())
        dest = HALF/group
        s.paths.write_once(dest/"protocol.json", info)
        generate = tr.Generator(model, entry["mode"], device)
        start = time.monotonic()
        checks = {}
        for rt, observations in data["views"].items():
            files = []
            for j in range(0, len(data["ids"]), s.BS):
                sl = slice(j, j+s.BS)
                path, key = half_file(info, rt, j)
                if not s.valid(path, key):
                    x = observations[sl].to(device)
                    z, v = generate(x)
                    if (not torch.isfinite(z).all() or z.min() < 0 or z.max() > 1
                            or (z-x).abs().max() > 8/255+2e-6 or not torch.isfinite(v).all()):
                        raise ValueError("Invalid image or descriptor")
                    s.save(path, dict(ids=data["ids"][sl], image=z.cpu(), low=v.cpu()), key)
                files.append(s.read(path.with_suffix(".json"))["sha256"])
            checks[rt] = s.json_hash(files)
            print(group, rt, round(time.monotonic()-start, 1), flush=True)
        s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), hashes=checks,
                           count=len(checks)*len(data["ids"])))
        del model, generate
        gc.collect()
        torch.cuda.empty_cache()


def half_archive(record, entry):
    dest = HALF/entry["group"]
    info, done = [s.read(dest/(k+".json")) for k in ("protocol", "complete")]
    if (done["protocol"] != s.json_hash(info) or info["code"] != code()
            or info["experiment"] != s.json_hash(record) or info["method"] != entry["group"]
            or entry["parameters"] != info["network"]["parameters"]
            or done["count"] != 24250 or set(done["hashes"]) != set(info["routes"])):
        raise ValueError("Incomplete smaller-strength archive")
    return info, done


@torch.no_grad()
def score_half(spec, device, record):
    data = half_inputs(record)
    readers = stream_score.Readers(spec, device)
    if (data["ids"] != readers.ids or not torch.equal(data["y"], readers.y)
            or not torch.equal(data["clean"], readers.clean.cpu())):
        raise ValueError("Unmatched original observations and class labels")
    entries = [half_archive(record, e) for e in record["models"]]
    groups = [meta["method"] for meta, _ in entries]
    tag = dict(methods=["raw", *groups], archive=[s.json_hash(done) for _, done in entries],
               experiment=s.json_hash(record), code=code(), generation="frozen", readers=list(readers.nets),
               protocol=benchmark.config(spec, entries[0][0]))
    dest = HALF/"benchmark"
    s.paths.write_once(dest/"protocol.json", tag)
    head = readers.nets["res"].backbone.fc
    checks = {}
    start = time.monotonic()
    for rt, inputs in data["views"].items():
        pending, rows, heads = [], [], []
        files = {m: [] for m in groups}
        observed = inputs.to(device)
        def fetch(j):
            ids = data["ids"][j:j+s.BS]
            images, features = [inputs[j:j+s.BS]], []
            for info, _ in entries:
                path, key = half_file(info, rt, j)
                block = s.load(path, key)
                if block["ids"] != ids:
                    raise ValueError("Changed image order")
                images.append(block["image"])
                features.append(block["low"])
                files[info["method"]].append(s.read(path.with_suffix(".json"))["sha256"])
            return j, torch.stack(images), torch.stack(features)
        for j, batch, vectors in stream_score.prefetch(fetch, range(0, len(readers.ids), s.BS)):
            sl = slice(j, j+s.BS)
            pending.append(readers.score(j, batch.to(device), observed))
            for group, v in zip(groups, vectors.to(device)):
                predictions = head(v).argmax(1).tolist()
                heads.extend(dict(route=rt, method=group, sample=sid, label=int(y), prediction=p)
                             for sid, y, p in zip(readers.ids[sl], readers.y[sl], predictions))
            if len(pending) >= 8:
                stream_score.emit(pending, rows, rt, tag["methods"], readers.ids, readers.y)
        stream_score.emit(pending, rows, rt, tag["methods"], readers.ids, readers.y)
        if (len(rows) != 2425*len(tag["methods"]) or len(heads) != 2425*len(groups)
                or any(s.json_hash(files[m["method"]]) != d["hashes"][rt] for m, d in entries)):
            raise ValueError("Incomplete paired outputs")
        for stem, records in ((rt, rows), (rt+"_semantic", heads)):
            s.write_rows(dest/(stem+".csv"), records)
            checks[stem] = s.sha(dest/(stem+".csv"))
        print(rt, len(rows), round(time.monotonic()-start, 1), flush=True)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(tag), hashes=checks,
                       n=2425, methods=tag["methods"], routes=list(data["views"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("val", "plan", "export", "half", "score"))
    p.add_argument("--device", choices=("cuda:0",))
    p.add_argument("--modes", choices=MODES, nargs="+")
    args = p.parse_args()
    if args.step != "plan" and not args.device:
        p.error("Select the sole visible CUDA device explicitly")
    if args.modes and args.step != "val":
        p.error("Partial execution is limited to the development data")
    if args.step == "plan":
        fixed = plan()
        freeze.exact(REGISTERED, fixed)
        print(fixed["groups"])
    elif args.step == "val":
        settings = s.setup(args.device)
        for mode in args.modes or MODES:
            development(settings, args.device, mode)
            gc.collect()
            torch.cuda.empty_cache()
    else:
        fixed = plan()
        if fixed != freeze.read(REGISTERED):
            raise ValueError("Unregistered amplitude study")
        settings = s.setup(args.device)
        if args.step == "export":
            with frozen.ArchiveSeries() as series:
                for entry in fixed["models"][1:]:
                    export(settings, args.device, entry, series)
                    gc.collect()
                    torch.cuda.empty_cache()
        elif args.step == "half":
            export_half(settings, args.device, fixed)
        else:
            score_half(settings, args.device, fixed)
