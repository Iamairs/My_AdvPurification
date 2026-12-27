"""Additional development-only isolations. Never fit a reader or change the registered tests."""
from __future__ import annotations

import argparse
import copy
import gc
import numpy as np
import torch

import experiment as ex
from experiment import s, DOC, DEVICE, BATCH
import evaluate as ev
import pair_tables as pt
import contrasts as ct

FAMILIES = ("direct75", "bridge75", "roll75")
LEVELS = (20, 40, 120)
SPLIT = "archive_single"


@torch.no_grad()
def normalization(spec, cases):
    ids, labels = cases["ids"], cases["y"]
    field = ex.reference_field(cases, "dev")
    z = ct.boot_counts(labels.numpy())
    rows, contrasts = [], []
    for group in FAMILIES:
        for t in LEVELS:
            tag = ex.key(group, t)
            shared, identity = s.model(spec, DEVICE)
            digest = ev.fit.load(shared, identity, group, t)
            old = shared.reader
            refit = ev.readout.get(shared, tag, digest)
            adjusted = copy.deepcopy(old)
            adjusted.mean.copy_(refit.mean)
            adjusted.scale.copy_(refit.scale)
            for name, v in old.state_dict().items():
                if name not in ("mean", "scale"):
                    torch.testing.assert_close(v, adjusted.state_dict()[name], atol=0, rtol=0)
            for rt in ex.DEV:
                directory = DOC/"normalization"/tag/rt
                protocol = s.read(DOC/"measurements"/tag/"dev"/rt/"protocol.json")
                cfg = dict(script=s.sha(__file__), input=s.json_hash(protocol), name=tag, route=rt,
                           field=s.ct.fingerprint([field]), n=len(ids), classifier=identity["classifier"],
                           old=s.ct.fingerprint(old.state_dict().values()),
                           standardized=s.ct.fingerprint(adjusted.state_dict().values()),
                           new=s.ct.fingerprint(refit.state_dict().values()), checkpoint=digest)
                s.paths.write_once(directory/"protocol.json", cfg)
                # Recompute the same first prediction for the 3 MLP treatments.
                bank = {"old": [], "standardized": [], "new": []}
                for x, e in zip(cases["views"][rt].split(BATCH), field.split(BATCH), strict=True):
                    x, e = x.to(DEVICE), e.to(DEVICE)
                    pair = [ev.readout.statistics(shared, x, u) for u in (e, -e)]
                    for key, reader in zip(bank, (old, adjusted, refit), strict=True):
                        bank[key].append((.5*sum(reader(v) for v in pair)).cpu())
                values = {k: torch.cat(parts) for k, parts in bank.items()}
                if (s.ct.fingerprint([values["old"]]) != protocol["refs"]["b2"]
                        or s.ct.fingerprint([values["new"]]) != protocol["refs"]["v"]):
                    raise ValueError(f"{tag}/{rt} old and refitted references differ from the main comparison")
                yhat = {k: torch.cat([shared.classifier.backbone.fc(x.to(DEVICE)).argmax(1).cpu()
                                     for x in v.split(BATCH)]) for k, v in values.items()}
                source = pt.records(DOC/"measurements"/tag/"dev"/rt, ids)
                for key, which in (("old", "b2"), ("new", "fit")):
                    if not torch.equal(yhat[key], torch.as_tensor(source[which]["ref"])):
                        raise ValueError("Reference classification differs")
                items = [dict(sample=sid, label=int(labels[i]), **{k: int(v[i]) for k, v in yhat.items()})
                         for i, sid in enumerate(ids)]
                ev.score.save_table(directory/"items.csv.gz", items)
                done = dict(protocol=s.json_hash(cfg), data=s.sha(directory/"items.csv.gz"),
                            standardized_reference=s.ct.fingerprint([values["standardized"]]))
                s.paths.write_once(directory/"complete.json", done)
                counts = {k: (v == labels).double().numpy() for k, v in yhat.items()}
                rows.append(dict(model=tag, route=rt, n=len(ids), **{k: int(v.sum()) for k, v in counts.items()}))
                for a, b in (("standardized", "old"), ("new", "standardized")):
                    change = ct.paired(100*counts[a][:, None], 100*counts[b][:, None], z, ["hit_pp"])[0]
                    contrasts.append(dict(model=tag, route=rt, n=len(ids), first=a, control=b, **change))
                print("matched feature normalization", rows[-1], flush=True)
            del shared, old, adjusted, refit
            gc.collect()
            torch.cuda.empty_cache()
    pt.write(DOC/"tables/dev/normalization.csv", rows)
    pt.write(DOC/"tables/dev/normalization_contrasts.csv", contrasts)


@torch.no_grad()
def archived(spec, cases):
    meta = s.read(DOC/"splits/dev.json")
    jobs = [dict(group=name, level=120, routes=list(ex.DEV), methods=["plain", "fit"]) for name in ex.HISTORICAL]
    s.paths.write_once(DOC/"splits"/(SPLIT+".json"), dict(meta, split=SPLIT, script=s.sha(__file__), tasks=jobs))
    source, identity = s.model(spec, DEVICE)
    refs = ev.reference_bank(source, identity, cases, "dev", ex.DEV, False)
    assess = ev.score.Assess(spec, source.classifier, ex.READERS)
    assess.prepare(cases)
    comparisons = []
    w = ct.boot_counts(cases["y"].numpy())
    for name in ex.HISTORICAL:
        net, base = s.model(spec, DEVICE)
        digest = ev.fit.load(net, base, name, 120)
        generator = ev.generate.Generator(net, name, 120, digest, single=True)
        for route in ex.DEV:
            output = generator.generate(cases, "dev", route)["image"]
            assess.score(cases, SPLIT, route, generator.tag, output, {"v": refs[route]}, {},
                         ("plain", "fit"), {"raw": cases["views"][route]})
            single = DOC/"measurements"/generator.tag/SPLIT/route
            cfg = s.read(single/"protocol.json")
            data = pt.records(single, cases["ids"])
            for suffix in ("", "_sde"):
                control = ex.key(name, 120)+suffix
                folder = DOC/"measurements"/control/"dev"/route
                old = s.read(folder/"protocol.json")
                if any(old[k] != cfg[k] for k in ("labels", "samples", "readers", "refs", "area", "extra")):
                    raise ValueError("Changed original conditions for the old denoiser")
                original = pt.records(folder, cases["ids"])
                reader = ct.reader_for(route)
                for m in ("plain", "fit"):
                    a, b = [ct.columns(part[m], part["raw"], reader) for part in (data, original)]
                    for row in ct.paired(np.column_stack(list(a.values())), np.column_stack(list(b.values())),
                                         w, list(a)):
                        comparisons.append(dict(model=generator.tag, control=control, route=route, reader=reader,
                                                method=m, n=len(cases["ids"]), **row))
        del net, generator
        gc.collect()
        torch.cuda.empty_cache()
    pt.summarize(SPLIT)
    pt.write(DOC/"tables"/SPLIT/"contrasts.csv", comparisons)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    tasks = {"normalization": normalization, "archived": archived}
    p.add_argument("tasks", choices=tuple(tasks), nargs="+")
    args = p.parse_args()
    settings = ex.setup()
    _, validation = ev.selection(settings, "dev", False)
    for task in args.tasks:
        tasks[task](settings, validation)
