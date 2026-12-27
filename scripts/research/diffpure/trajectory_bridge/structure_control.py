"""Secondary, fixed 20-level fidelity diagnostics versus the same reference on the input."""
from __future__ import annotations

import gc
import torch

import experiment as ex
from experiment import s, DEVICE, BATCH, DOC
import evaluate as ev
import pair_tables as pt

GROUPS = ("prior", "direct75", "bridge75", "roll75")
MAIN = ("plain", "fit", "zero", "q50", "q90", "fit15", "zero_15", "q50_15", "q90_15")
EXTERNAL = ("plain", "fit", "zero", "q50", "q90", "q50_15")
DIRECT = ("fit", "zero", "q50", "q50_15")


def protocol():
    groups = []
    for group in GROUPS:
        groups.append((group, ex.PRIMARY, MAIN))
        if group in ("direct75", "roll75"):
            groups.append((group, tuple(k for k in ex.panels.VIEWS if k not in ex.PRIMARY), EXTERNAL))
    return groups


def baseline_tables(net, pack, vector):
    """Same clean calibration partition, zero reverse steps only for the ablation."""
    with torch.no_grad():
        raw = torch.cat([net(x.to(DEVICE)).cpu() for x in pack["views"]["clean"].split(BATCH)])
        ref = net.backbone.fc(vector.to(DEVICE)).cpu()
        return {name: ex.semantic.calibrate(raw, ref, q)[None] for name, q in ev.generate.QUANTILES.items()}


def evaluate(spec, pack, cal, group, routes, variants, assess):
    shared, identity = s.model(spec, DEVICE)
    tag = ex.key(group, 20)
    digest = ev.fit.load(shared, identity, group, 20)
    old = None
    if group != "prior":
        old = shared.reader
        shared.reader = ev.readout.get(shared, tag, digest)
    job = ev.generate.Generator(shared, group, 20, digest)

    def reference(data, split, route):
        name = "prior" if group == "prior" else tag
        return ev.readout.observe(shared, data, name, split, route, digest, older=old)["v"]

    clean_ref = reference(cal, "cal", "clean")
    tables = ev.load_tables(job, cal, clean_ref)
    direct = baseline_tables(shared.classifier, cal, clean_ref)
    s.paths.write_once(DOC/"no_reverse"/(tag+".json"),
                       dict(n=len(clean_ref), samples=s.json_hash(cal["ids"]), code=s.sha(__file__),
                            reference=s.ct.fingerprint([clean_ref]), tau={k: v.tolist() for k, v in direct.items()}))
    for rt in routes:
        v = reference(pack, "test", rt)
        base = job.generate(pack, "test", rt)["image"]
        extras = {"raw": pack["views"][rt]}
        folder = DOC/"measurements"/tag/"detail"/rt
        if not (folder/"complete.json").exists():
            with torch.no_grad():
                for kind in DIRECT:
                    pieces = []
                    for x, u in zip(pack["views"][rt].split(BATCH), v.split(BATCH), strict=True):
                        pieces.append(assess.edit(kind, x.to(DEVICE), u.to(DEVICE), direct).cpu())
                    extras["input_"+kind] = torch.cat(pieces)
            assess.score(pack, "detail", rt, tag, base, {"v": v}, tables, variants, extras)
        cfg = s.read(folder/"protocol.json")
        if (cfg["refs"]["v"] != s.ct.fingerprint([v]) or cfg["base"] != s.ct.fingerprint([base])
                or cfg["samples"] != s.json_hash(pack["ids"])):
            raise ValueError(f"{tag}/{rt} output mismatch")


def main():
    spec = ex.setup()
    cal, cases = ev.selection(spec, "test", False)
    manifest = s.read(DOC/"splits/test.json")
    tasks = protocol()
    info = dict(manifest, split="detail", script=s.sha(__file__),
                tasks=[dict(group=name, level=20, routes=list(routes),
                            methods=[*variants, *["input_"+kind for kind in DIRECT]])
                       for name, routes, variants in tasks])
    s.paths.write_once(DOC/"splits/detail.json", info)
    classifier = s.paths.classifier(spec, DEVICE).eval().requires_grad_(False)
    assess = ev.score.Assess(spec, classifier, ex.READERS)
    assess.prepare(cases)
    for group, routes, variants in tasks:
        evaluate(spec, cases, cal, group, routes, variants, assess)
        gc.collect()
        torch.cuda.empty_cache()
    pt.summarize("detail")


if __name__ == "__main__":
    main()
