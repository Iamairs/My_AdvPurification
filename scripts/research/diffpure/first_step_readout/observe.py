"""Replay the frozen 100/180 observation on the 413 validation chips only. No attacks or fitting."""
from pathlib import Path
import math
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"semantic_reverse"))
import cohort as c
from cohort import s
import fit_local_effect as fit
import collect_shared as original

DOC = s.paths.ROOT/"docs/research/diffpure/first_step_readout/results"
ROOT = s.paths.ROOT/"outputs/diffpure/diagnostics/first_step_readout_20261228"
PILOT = c.DOC/"pilot"
ROUTES = {"clean": "raw", "pgd": "raw_current", "old": "raw_old"}
BATCH = 10
SEED = 27121


def setup():
    spec = s.setup("cpu")
    torch.set_num_threads(5)
    samples, src = c.val.data.paired(spec, "val")
    ids, y = samples["ids"], samples["y"]
    ref = fit.fields(samples["raw"], SEED)
    parent = s.read(PILOT/"generated/A/protocol.json")
    validation = parent["validation"]
    if (len(ids) != 413 or validation["seed"] != SEED or validation["samples"] != s.json_hash(ids)
            or validation["labels"] != s.json_hash(y.tolist()) or validation["source"] != src
            or validation["reference"] != s.ct.fingerprint([ref]) or validation["split"] != "val"
            or validation["validation"] != spec["splits"]["val"] or validation["data"] != s.PARENT):
        raise ValueError("Wrong pairing, perturbation cache or Gaussian field")
    return spec, samples, ref, parent


def metadata():
    cfg = s.read(DOC/"observation.json")
    done = s.read(DOC/"complete.json")
    if (cfg["code"]["observe"] != s.sha(__file__) or done["protocol"] != s.json_hash(cfg)
            or cfg["previous"] != s.json_hash(s.read(PILOT/"generated/A/protocol.json"))
            or len(done["files"]) != math.ceil(cfg["n"]/BATCH)):
        raise ValueError("Observation identity changed")
    return cfg, done


def batch(meta, j, ids):
    cfg, done = meta
    file = ROOT/"observations"/f"{j:04d}.pt"
    part = s.load(file, [s.json_hash(cfg), j])
    if (part["ids"] != ids or s.read(file.with_suffix(".json"))["sha256"] != done["files"][j//BATCH]):
        raise ValueError("Observation shard was changed")
    return part["cases"]


def sigma(process, number):
    a = float(process.alphas_cumprod[number-1])
    return .5*math.sqrt((1-a)/a)


def run_one(model, x, r, check):
    # Capture the noise estimate from the *same* official observation, prior to x0 clipping.
    predicted = []
    hook = model.purifier.model.register_forward_hook(lambda m, args, z: predicted.append(z[:, :1].contiguous()))
    try:
        u, v = model.observe(x, r)
    finally:
        hook.remove()
    if len(predicted) != 1 or not torch.isfinite(v).all() or not torch.isfinite(u).all():
        raise ValueError("Expected one finite estimate")
    if check:
        process = model.purifier.process
        y = x+sigma(process, 100)*r
        formula = (y-sigma(process, 180)*predicted[0]).clamp(0, 1)
        torch.testing.assert_close(u, formula, atol=6e-7, rtol=0)
        torch.testing.assert_close(v, model.reference(x, r), atol=0, rtol=0)
    return dict(image=u, vector=v, eps=predicted[0])


@torch.no_grad()
def main():
    spec, samples, ref, parent = setup()
    model, identity = s.model(spec, "cpu")
    if identity != parent["validation"]["model"] or (model.actual, model.condition) != (100, 180):
        raise ValueError("Different observer")
    proc, net = model.purifier.process, model.classifier
    cfg = dict(stage="frozen post hoc observation replay", split="val", device="cpu", threads=5, batch=BATCH, n=413,
               model=identity, previous=s.json_hash(parent), reference_seed=SEED, field=s.ct.fingerprint([ref]),
               routes=ROUTES, sigma={str(q): sigma(proc, q) for q in (100, 180)}, torch=str(torch.__version__),
               code=s.signatures(__file__, c.__file__, s.__file__, fit.__file__, s.tr.__file__, s.ablation.__file__,
                                 s.conditioned.__file__, s.shared.__file__, s.dual.__file__, c.val.data.__file__))
    s.paths.write_once(DOC/"observation.json", cfg)
    ids, y = samples["ids"], samples["y"]
    pack = s.read_csv(PILOT/"scores/references.csv")
    archived = {(r["sample"], r["route"]): int(r["own"]) for r in pack}
    if len(archived) != len(ids)*len(ROUTES):
        raise ValueError("Incomplete pilot table")
    start, hashes, results = time.monotonic(), [], []
    for j in range(0, len(ids), BATCH):
        sl = slice(j, j+BATCH)
        path, key = ROOT/"observations"/f"{j:04d}.pt", [s.json_hash(cfg), j]
        if not s.valid(path, key):
            cases = {}
            for rt, k in ROUTES.items():
                x = samples[k][sl]
                check = j == 0 or j+BATCH >= len(ids)
                cases[rt] = {tag: run_one(model, x, sign*ref[sl], check)
                             for tag, sign in (("plus", 1), ("minus", -1))}
            s.save(path, dict(ids=ids[sl], cases=cases), key)
        saved = s.load(path, key)
        if saved["ids"] != ids[sl]:
            raise ValueError("Unexpected validation order")
        hashes.append(s.read(path.with_suffix(".json"))["sha256"])
        for rt, row in saved["cases"].items():
            v = .5*(row["plus"]["vector"]+row["minus"]["vector"])
            prediction = net.backbone.fc(v).argmax(1)
            for i, sid in enumerate(ids[sl]):
                results.append(dict(sample=sid, route=rt, label=int(y[j+i]), archived=archived[sid, rt],
                                    replay=int(prediction[i])))
        if j % 50 == 0 or j+BATCH >= len(ids):
            print("replayed", min(j+BATCH, len(ids)), round(time.monotonic()-start, 1),
                  "s, label differences", sum(r["archived"] != r["replay"] for r in results), flush=True)
    s.write_rows(DOC/"replay.csv", results)
    done = dict(protocol=s.json_hash(cfg), files=hashes, predictions=s.sha(DOC/"replay.csv"),
                n=len(results), differences=sum(r["archived"] != r["replay"] for r in results))
    s.paths.write_once(DOC/"complete.json", done)
    print("checked", len(results), "decisions with", done["differences"], "differences")


if __name__ == "__main__":
    main()
