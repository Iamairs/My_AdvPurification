"""Supplement the level-120 DDIM-20 comparison on all external input sources. No selection."""
from __future__ import annotations

import gc
import torch

import experiment as ex
from experiment import s, DEVICE, DOC
import evaluate as ev
import pair_tables as pt

GROUPS = ("prior", "direct75", "bridge75")
SPLIT = "matched_single"
METHODS = ("plain", "fit", "q90")
ROUTES = tuple(rt for rt in ex.panels.VIEWS if rt not in ex.PRIMARY)


def main():
    spec = ex.setup()
    cal, cases = ev.selection(spec, "test", False)
    manifest = s.read(DOC/"splits/test.json")
    jobs = [dict(group=name, level=120, routes=list(ROUTES), methods=list(METHODS)) for name in GROUPS]
    s.paths.write_once(DOC/"splits"/(SPLIT+".json"), dict(manifest, split=SPLIT, script=s.sha(__file__),
                       tasks=jobs, selection="additional controls for existing 120 single-path analysis"))
    assess = ev.score.Assess(spec, s.paths.classifier(spec, DEVICE), ex.READERS)
    assess.prepare(cases)
    for group in GROUPS:
        shared, identity = s.model(spec, DEVICE)
        digest = ev.fit.load(shared, identity, group, 120)
        tag = ex.key(group, 120)
        job = ev.generate.Generator(shared, group, 120, digest, single=True)
        old = None
        if group != "prior":
            old = shared.reader
            shared.reader = ev.readout.get(shared, tag, digest)
        name = "prior" if group == "prior" else tag
        clean_ref = ev.readout.observe(shared, cal, name, "cal", "clean", digest, older=old)["v"]
        tables = ev.load_tables(job, cal, clean_ref)
        for route in ROUTES:
            reference = ev.readout.observe(shared, cases, name, "test", route, digest, older=old)["v"]
            base = job.generate(cases, "test", route)["image"]
            assess.score(cases, SPLIT, route, job.tag, base, {"v": reference}, tables, METHODS,
                         {"raw": cases["views"][route]})
            cfg = s.read(DOC/"measurements"/job.tag/SPLIT/route/"protocol.json")
            other = s.read(DOC/"measurements/roll75_120_single/single_test"/route/"protocol.json")
            same = s.read(DOC/"measurements"/job.tag/"single_test/clean/protocol.json")
            if (any(cfg[k] != other[k] for k in ("labels", "samples", "readers", "variants", "settings", "area", "extra"))
                    or cfg["thresholds"] != same["thresholds"]):
                raise ValueError(f"{group}/{route} unpaired reader or altered settings")
        print("verified independent source controls", job.tag, flush=True)
        del shared, old, job
        gc.collect()
        torch.cuda.empty_cache()
    pt.summarize(SPLIT)


if __name__ == "__main__":
    main()
