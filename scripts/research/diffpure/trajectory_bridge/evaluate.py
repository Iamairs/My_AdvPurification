"""Freeze split, fit the new clean-feature MLP, calibrate, generate and score in sequence."""
from __future__ import annotations

import argparse
import gc
import time

import torch

import experiment as ex
from experiment import s, DEVICE, BATCH, DOC, path, semantic
import train_bridge as fit
import sample_bridge as generate
import readout
import score

DEV_METHODS = ("plain", "fit", "zero", "q50", "q90", "fit15", "zero_15", "q50_15", "q90_15")
DEFAULT_TEST = ("plain", "fit", "zero", "q90")


def selection(spec, split, smoke):
    pool = ex.validation(spec)
    cal = ex.subset(pool, pool["cal"][:10] if smoke else pool["cal"])
    # Do not let a calibration consumer acquire any perturbed observations.
    cal["views"] = {"clean": cal["views"]["clean"]}
    if split == "dev":
        cases = ex.subset(pool, pool["val"][:13] if smoke else pool["val"])
    else:
        cases = ex.test(spec)
    if set(cases["ids"]) & set(cal["ids"]):
        raise ValueError("Calibration leaked into assessment")
    if not smoke:
        s.paths.write_once(DOC/"splits"/(split+".json"), dict(
            split=split, samples=cases["ids"], labels=s.json_hash(cases["y"].tolist()), parent=cases["parent"],
            n=len(cases["ids"]), calibration=cal["ids"], calibration_n=len(cal["ids"]),
            masks=s.json_hash(ex.reference_masks.tag(spec, "val" if split == "dev" else split)),
            field=s.ct.fingerprint([cases["field"]]), independent=s.ct.fingerprint([ex.reference_field(cases, split)])))
    return cal, cases


def reference_bank(shared, identity, pack, split, routes, smoke, historical=False):
    return {route: readout.observe(shared, pack, "prior", split, route, identity["checkpoint"],
                                  historical=historical, save=not smoke)["v"] for route in routes}


def load_tables(job, cal, vectors):
    info = s.read(DOC/"calibration"/(job.tag+".json"))
    if (info["protocol"] != s.json_hash(job.info(cal, "cal", "clean", "plain"))
            or info["ids"] != cal["ids"] or info["reference"] != s.ct.fingerprint([vectors])
            or info["quantiles"] != generate.QUANTILES):
        raise ValueError("Thresholds changed after development")
    return {k: torch.tensor(v) for k, v in info["thresholds"].items()}


def evaluate(spec, group, level, cal, cases, assess, previous, training, args):
    begin = time.monotonic()
    shared, identity = s.model(spec, DEVICE)
    digest = fit.load(shared, identity, group, level)
    old = group in ex.HISTORICAL
    changed = not old and group != "prior"
    single = group == "prior" and level == 180
    job = generate.Generator(shared, group, level, digest, args.sampler, single=single)
    original_reader = None
    if changed:
        original_reader = shared.reader
        if args.split == "test":
            shared.reader = readout.get(shared, job.tag, digest)
        else:
            shared.reader = readout.fit(shared, spec, job.tag, digest, training)
    tables = {}
    if not old and not single:
        cv = readout.observe(shared, cal, job.tag if changed else "prior", "cal", "clean", digest,
                             older=original_reader, save=not args.smoke)["v"]
        if args.split == "test":
            tables = load_tables(job, cal, cv)
        else:
            tables = generate.calibration(job, cal, cv, smoke=args.smoke)
    clean_run = None
    for route in args.routes:
        if changed:
            refs = readout.observe(shared, cases, job.tag, args.split, route, digest,
                                   older=original_reader, save=not args.smoke)
            refs["b1"] = previous[route]
        else:
            refs = {"v": previous[route]}
        baseline = job.generate(cases, args.split, route, smoke=args.smoke)
        if route == "clean":
            clean_run = baseline
        if (args.split == "dev" and route != "clean" and not args.smoke and clean_run is not None
                and job.sampler == "ddim" and not old):
            score.path_diagnostics(job, cases, route, clean_run, baseline)
        extras = {"raw": cases["views"][route]}
        if single or old:
            variants = ["plain", "fit"]
        elif args.split == "dev":
            variants = list(DEV_METHODS)
            if changed:
                variants += ["b1", "b2"]
        else:
            variants = list(args.methods)
        if not single and not old and (args.split == "dev" or args.late):
            settings = dict(v=refs["v"], tau=tables["q90"], strength=.6, name="q90")
            extras["late"] = job.generate(cases, args.split, route, late=settings, smoke=args.smoke)["image"]
        if args.smoke:
            x, field = cases["views"][route][:BATCH].to(DEVICE), cases["field"][:BATCH].to(DEVICE)
            obs = ex.reference_field(cases, args.split)[:BATCH].to(DEVICE)
        outputs = assess.score(cases, args.split, route, job.tag, baseline["image"], refs, tables,
                               variants, extras, smoke=args.smoke)
        if args.smoke and not single and not old:
            with torch.no_grad():
                for kind, variant in (("semantic", "q90"), ("feature", "fit"), ("late", "late")):
                    purifier = semantic.TrajectoryBridge(shared, level, kind, tables["q90"].to(DEVICE))
                    direct = purifier(x, field, obs)
                    torch.testing.assert_close(direct, outputs[variant][:BATCH].to(DEVICE), atol=0, rtol=0)
                print("smoke exact ordinary inference verified", route, flush=True)
        del baseline, extras
    if not old:
        expected = s.read(DOC/"train"/job.tag/"complete.json")["ema"] if changed else identity["ema"]
        if s.ct.fingerprint(shared.purifier.model.parameters()) != expected:
            raise ValueError("Sampling changed the denoiser")
    print("finished", job.tag, args.split, round(time.monotonic()-begin, 2), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", required=True, type=int, choices=(20, 40, 120, 180))
    parser.add_argument("--groups", nargs="+", required=True, choices=("prior", *path.GROUPS, *ex.HISTORICAL))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--routes", nargs="+", choices=(*ex.DEV, *ex.panels.VIEWS))
    parser.add_argument("--sampler", choices=("ddim", "sde"), default="ddim")
    parser.add_argument("--methods", nargs="+", choices=[m for m in score.METHODS if m not in ("b1", "b2")],
                        default=DEFAULT_TEST)
    parser.add_argument("--late", action="store_true")
    args = parser.parse_args()
    args.routes = args.routes or (ex.DEV if args.split == "dev" else ex.PRIMARY)
    if (args.level == 180 and args.groups != ["prior"]) or (args.smoke and args.groups != ["prior"]):
        raise ValueError("Only 42026 is used for smoke and the legacy 180 baseline")
    if args.split == "test" and (args.smoke or args.sampler != "ddim" or "plain" not in args.methods
                                 or any(g in ex.HISTORICAL for g in args.groups)):
        raise ValueError("Test requires a completed shared model and a no-guidance control")
    if args.split == "test":
        plan = s.read(DOC/"test_plan.json")
        for group in args.groups:
            entry = plan["groups"][ex.key(group, args.level)]
            for route in args.routes:
                setting = entry["main" if route in ex.PRIMARY else "transfer"]
                if not setting or list(args.methods) != setting["methods"] or args.late != setting["late"]:
                    raise ValueError("Not the registered test variants")
    spec = ex.setup()
    cal, cases = selection(spec, args.split, args.smoke)
    training = None
    if args.split == "dev" and any(g in path.GROUPS for g in args.groups):
        training = ex.train_manifest(spec)
    source, identity = s.model(spec, DEVICE)
    references = reference_bank(source, identity, cases, args.split, args.routes, args.smoke,
                                historical=args.level == 180)
    classifier = source.classifier
    del source
    torch.cuda.empty_cache()
    assess = score.Assess(spec, classifier, ex.READERS)
    assess.prepare(cases)
    for group in args.groups:
        evaluate(spec, group, args.level, cal, cases, assess, references, training, args)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
