"""Evaluate placement consistency using the same four coordinates as the held-out translation check."""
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
import study as s
import train_paired_position as train
import translation_eval as ref


MODES = train.paired.MODES
CONTROL = ref.tag(train.CONTROL)
DEST = {kind: s.DOC/("paired_position_"+kind) for kind in ("val", "test")}
REGISTERED = freeze.ROOT/"paired_position.json"
OFFSETS = ref.OFFSETS["test"]


def name(mode):
    train.paired.settings(mode)
    return "paired_"+mode


def pairs():
    contrasts = [[name(mode), base] for mode in MODES for base in (CONTROL, "iso_low")]
    contrasts.extend([[name(a), name(b)] for a, b in (
        ("anchor", "uniform"), ("symmetric", "uniform"), ("combined", "symmetric"),
        ("combined", "anchor"), ("combined", "uniform"))])
    return contrasts


def code():
    return dict(ref.code(), **s.signatures(__file__, train.__file__, train.paired.__file__, ref.__file__,
                                           benchmark.__file__, ref.structure.__file__))


def training(mode):
    root = train.DEST/train.name(mode)
    cfg, done, engine = [s.read(root/(k+".json")) for k in ("protocol", "complete", "engine")]
    base = s.read(train.baseline.DEST/train.baseline.name(train.CONTROL)/"complete.json")
    if (cfg["plan"] != s.sha(train.PLAN) or done["protocol"] != s.json_hash(cfg)
            or cfg["mode"] != mode or cfg["objective"]["paired"] != train.paired.settings(mode)
            or done["step"] != train.STEPS or engine["protocol"] != done["protocol"]
            or done["trace"] != s.sha(root/"trace.csv") or done["engine"] != s.sha(root/"engine.json")
            or done["shifts"] != s.ct.fingerprint([train.paired.shifts(mode, train.STEPS)])
            or done["initial"] != base["parameters"] or done["targets"] != base["targets"]
            or len(engine["checks"]) != 2 or any(e["max_abs"] for e in engine["checks"])):
        raise ValueError(f"Incomplete training lineage for {mode}")
    return done, engine["draws"]


def plan():
    report = s.read(DEST["val"]/"verified.json")
    primary = freeze.read(freeze.ROOT/"primary.json")
    translation = freeze.read(ref.REGISTERED)
    if (not report["eligible"] or report["registered"] != s.sha(train.PLAN) or report["code"] != code()
            or any(s.sha(DEST["val"]/(k+".csv")) != v for k, v in report["tables"].items())
            or translation != ref.plan() or translation["plan"] != s.json_hash(primary)):
        raise ValueError("This supplemental comparison did not qualify or has changed")
    entries = [e for e in translation["models"] if e["group"] in ("iso_low", CONTROL)]
    draws = set()
    for mode in MODES:
        method = name(mode)
        done, fingerprint = training(mode)
        draws.add(fingerprint)
        folder = DEST["val"]/method
        if (s.sha(folder/"complete.json") != report["outputs"][method]
                or s.read(folder/"protocol.json")["weights"] != done):
            raise ValueError("Changed development lineage")
        entries.append(dict(group=method, run=train.name(mode), mode=mode, scope="all", step=done["step"],
                            parameters=done["parameters"], methods={method: dict(source="self", periodic=True)}))
    if len(draws) != 1 or len(entries) != 6:
        raise ValueError("Different draws or missing controls")
    return dict(tag="paired_position", plan=s.json_hash(primary), panel=primary["panel"],
                translation=s.json_hash(translation), registered=s.sha(train.PLAN), development=s.json_hash(report),
                groups=["foundation", "selected"]+[e["group"] for e in entries], models=entries, comparisons=pairs())


@torch.no_grad()
def measure(spec, mode, kind, device):
    start = time.monotonic()
    key = name(mode)
    dest = DEST[kind]/key
    model, identity = train.load_net(spec, mode, device)
    if kind == "val":
        other, digest = ref.val.previous(spec, device)
        source = s.json_hash(ref.val.metadata())
        count = 413
    else:
        other = panels.network(spec, "mob", device)
        digest = s.json_hash(s.read(panels.DEST/"protocol.json"))
        source = s.json_hash(frozen.metadata(key))
        count = 2425
    info = dict(kind=kind, method=key, weights=identity, source=source, secondary=digest, code=code(),
                current=spec["classifier"]["sha256"], offsets=[list(a) for a in OFFSETS],
                routes=list(ref.ROUTES[kind]), plan=s.sha(train.PLAN), n=count)
    s.paths.write_once(dest/"protocol.json", info)
    expected = count*len(ref.ROUTES[kind])*len(OFFSETS)
    if (dest/"complete.json").exists():
        done = s.read(dest/"complete.json")
        if (done["count"] != expected or done["protocol"] != s.json_hash(info)
                or done["items"] != s.sha(dest/"items.csv")):
            raise ValueError("Different positional measurements")
        return
    nets = dict(res=s.paths.classifier(spec, device), other=other)
    generate = ref.Generator(model, mode, device)
    metrics = fast_measure.FixedMeasures(device)
    read = replay.ExactReplay(lambda *args: ref.score(nets, *args), s.BS)
    rows = []
    for j, rt, x, ids, y, clean, masks, original in ref.groups(spec, kind, device, key):
        base, desc = generate(x)
        if original is not None:
            torch.testing.assert_close(base.cpu(), original, rtol=0, atol=0)
        packets = []
        for off in OFFSETS:
            z, v = (base, desc) if off == (0, 0) else ref.moved(generate, x, off)
            stats = dict(**metrics(z, clean, x, *masks), **read(z, v, y),
                         rms=ref.structure.spread(z-base), maximum=(z-base).abs().flatten(1).amax(1)*255,
                         linf=(z-x).abs().flatten(1).amax(1)*255, feature=(v-desc).square().mean(1).sqrt())
            packets.append(fast_measure.pack(stats))
        for off, matrix in zip(OFFSETS, torch.stack(packets).cpu()):
            group = benchmark.to_records(rt, key, ids, y.cpu(), stats, matrix)
            rows.extend(dict(r, dy=off[0], dx=off[1]) for r in group)
        if j % 500 == 0 and rt == "clean":
            print(kind, key, j, round(time.monotonic()-start, 1), flush=True)
    if (len(rows) != expected or generate.checked != {s.BS, count % s.BS}
            or max(r["linf"] for r in rows) > 8.001):
        raise ValueError("Invalid placement outputs")
    s.write_rows(dest/"items.csv", rows)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(info), count=expected,
                       items=s.sha(dest/"items.csv")))
    print("verified", kind, key, len(rows), flush=True)


@torch.no_grad()
def export(spec, device, entry, series):
    group, mode = entry["group"], entry["mode"]
    model, identity = train.load_net(spec, mode, device)
    meta = dict(network=identity, entry=entry)
    if identity["parameters"] != entry["parameters"] or identity["step"] != entry["step"]:
        raise ValueError("Changed checkpoint")
    if (frozen.DEST/group/"complete.json").exists():
        info = frozen.metadata(group)
        if (info["model"] != meta or info["code"] != code() or info["routes"] != list(panels.VIEWS)
                or info["methods"] != [group]):
            raise ValueError("Different generated images")
        return
    generate = ref.Generator(model, mode, device)
    info, data, _ = frozen.initialize(group, spec, [group], panels.VIEWS, meta, code(), device, series=series)
    start = time.monotonic()
    with frozen.ImageWriter(info) as writer:
        for j in range(0, len(data["ids"]), s.BS):
            sl = slice(j, j+s.BS)
            for rt in panels.VIEWS:
                if s.valid(*frozen.file(info, rt, j)):
                    continue
                x = data["views"][rt][sl].to(device)
                z, desc = generate(x)
                writer.submit(rt, j, data["ids"][sl], {group: z}, x, [group], extra=dict(low=desc.cpu()))
            if j % 500 == 0:
                print(group, j, round(time.monotonic()-start, 1), flush=True)
    series.submit(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("val", "plan", "export", "test"))
    p.add_argument("--device", choices=["cuda:0"])
    args = p.parse_args()
    if args.step == "plan":
        fixed = plan()
        freeze.exact(REGISTERED, fixed)
        print(fixed["groups"])
    else:
        if not args.device:
            p.error("Select the sole visible device explicitly")
        if args.step != "val" and plan() != s.read(REGISTERED):
            raise ValueError("Missing or different supplementary lock")
        spec = s.setup(args.device)
        if args.step == "export":
            with frozen.ArchiveSeries() as series:
                for entry in plan()["models"][2:]:
                    export(spec, args.device, entry, series)
                    gc.collect()
                    torch.cuda.empty_cache()
        else:
            for mode in MODES:
                measure(spec, mode, args.step, args.device)
                gc.collect()
                torch.cuda.empty_cache()
