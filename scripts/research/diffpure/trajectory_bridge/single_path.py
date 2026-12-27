"""Complementary single-path control. Reuse exactly the fitted models, references and Gaussian fields."""
from __future__ import annotations

import argparse
import gc
import time

import torch

import experiment as ex
from experiment import s, DOC, DEVICE
import evaluate as ev
import pair_tables as pt

GROUPS = ("prior", "direct75", "bridge75", "roll75")
LEVELS = (120, 40, 20)
VARIANTS = ("plain", "fit", "zero", "q50", "q90", "fit15", "zero_15", "q50_15", "q90_15")


def protocol(split):
    if split == "dev":
        return [(name, level, ex.DEV, VARIANTS) for level in LEVELS for name in GROUPS]
    # Explicit, additional 120-level comparison. No reselection of the main candidates.
    jobs = [(name, 120, ex.PRIMARY, VARIANTS) for name in GROUPS]
    other = tuple(rt for rt in ex.panels.VIEWS if rt not in ex.PRIMARY)
    jobs.append(("roll75", 120, other, ("plain", "fit", "q90")))
    return jobs


def single(spec, pack, cal, split, group, level, routes, methods, assess):
    start = time.monotonic()
    shared, identity = s.model(spec, DEVICE)
    digest = ev.fit.load(shared, identity, group, level)
    base = ex.key(group, level)
    job = ev.generate.Generator(shared, group, level, digest, single=True)
    old = None
    if group != "prior":
        old = shared.reader
        shared.reader = ev.readout.get(shared, base, digest)

    def reference(data, part, rt):
        return ev.readout.observe(shared, data, base if old is not None else "prior", part, rt, digest, older=old)["v"]

    clean_vector = reference(cal, "cal", "clean")
    if split == "dev":
        limits = ev.generate.calibration(job, cal, clean_vector)
    else:
        limits = ev.load_tables(job, cal, clean_vector)
    for route in routes:
        refs = {"v": reference(pack, split, route)}
        restored = job.generate(pack, split, route)
        extras = {"raw": pack["views"][route]}
        if split == "dev":
            cond = dict(name="q90", v=refs["v"], tau=limits["q90"], strength=.6)
            extras["late"] = job.generate(pack, split, route, late=cond)["image"]
        assess.score(pack, "single_"+split, route, job.tag, restored["image"], refs, limits,
                     methods, extras)
        # No distribution shift from changing the observation or caller batch size is allowed.
        paired = DOC/"measurements"/base/split/route/"protocol.json"
        if paired.exists():
            a = s.read(paired)
            b = s.read(DOC/"measurements"/job.tag/("single_"+split)/route/"protocol.json")
            if a["refs"]["v"] != b["refs"]["v"] or a["readers"] != b["readers"] or a["samples"] != b["samples"]:
                raise ValueError("Reference, samples or readers changed in the single path control")
    print("verified single-path comparison", job.tag, split, round(time.monotonic()-start, 1), flush=True)


def main(split):
    spec = ex.setup()
    cal, pack = ev.selection(spec, split, False)
    manifest = s.read(DOC/"splits"/(split+".json"))
    tasks = protocol(split)
    meta = dict(manifest, split="single_"+split, tasks=[dict(group=g, level=t, routes=list(routes),
                methods=list(methods)) for g, t, routes, methods in tasks], script=s.sha(__file__))
    s.paths.write_once(DOC/"splits"/("single_"+split+".json"), meta)
    classifier = s.paths.classifier(spec, DEVICE).eval().requires_grad_(False)
    assess = ev.score.Assess(spec, classifier, ex.READERS)
    assess.prepare(pack)
    for group, level, routes, methods in tasks:
        single(spec, pack, cal, split, group, level, routes, methods, assess)
        gc.collect()
        torch.cuda.empty_cache()
    pt.summarize("single_"+split)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("dev", "test"))
    main(p.parse_args().split)
