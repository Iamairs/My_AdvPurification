"""Batch-aligned, stratified test subset for pipeline checks only. Never select a model here."""
from __future__ import annotations

import argparse
import gc
import hashlib
import torch

import experiment as ex
from experiment import s, DOC, TEMP, DEVICE, BATCH
import evaluate as ev
import structure_control as sc
import single_path as sp
import pair_tables as pt
import contrasts as ct

FOLDER = DOC/"smoke_panel"
EXTRA = tuple(rt for rt in ex.panels.VIEWS if rt not in ex.PRIMARY)


def select_batches(ids, y):
    # Preserve original ten-image batches so single and double path comparisons can be bit-checked.
    blocks = {}
    for j in range(0, len(ids)-BATCH+1, BATCH):
        group = y[j:j+BATCH]
        if len(set(group)) == 1:
            score = hashlib.sha256(("28189/"+ids[j]).encode()).hexdigest()
            blocks.setdefault(group[0], []).append((score, j))
    if set(blocks) != set(range(10)):
        raise ValueError("No aligned test batch for one of the ten classes")
    return [i for label in range(10) for j in [min(blocks[label])[1]] for i in range(j, j+BATCH)]


def jobs():
    for group in sc.GROUPS:
        yield "detail", group, 20, ex.PRIMARY+(EXTRA if group in ("direct75", "roll75") else ())
    for group in ("bridge75", "roll75"):
        yield "test", group, 40, ex.PRIMARY+EXTRA
    for group in sc.GROUPS:
        yield "single_test", group, 120, ex.PRIMARY+(EXTRA if group == "roll75" else ())
        if group != "roll75":
            yield "matched_single", group, 120, EXTRA


def variants(part, route):
    if part == "detail":
        methods = sc.MAIN if route in ex.PRIMARY else sc.EXTERNAL
        return (*methods, *("input_"+k for k in sc.DIRECT))
    if part == "test":
        selected = s.read(DOC/"test_plan.json")["chosen"]
        if selected["level"] != 40 or selected["method"] != "q50_15":
            raise ValueError("This smoke panel was written for the frozen level-40 diagnosis")
        if route in ex.PRIMARY:
            return (*ev.DEV_METHODS, "late")
        return ("plain", "fit", "q90", "q50_15")
    return sp.VARIANTS if route in ex.PRIMARY else ("plain", "fit", "q90")


@torch.no_grad()
def pilot(spec, cal, sample, obs, assess, part, group, level, routes):
    shared, identity = s.model(spec, DEVICE)
    digest = ev.fit.load(shared, identity, group, level)
    tag = ex.key(group, level)
    job = ev.generate.Generator(shared, group, level, digest, single=level == 120)
    old = None
    if group != "prior":
        old = shared.reader
        shared.reader = ev.readout.get(shared, tag, digest)
    name = "prior" if group == "prior" else tag
    vec = ev.readout.observe(shared, cal, name, "cal", "clean", digest, older=old)["v"]
    tau = ev.load_tables(job, cal, vec)
    direct = sc.baseline_tables(shared.classifier, cal, vec) if part == "detail" else None
    for rt in routes:
        dst = FOLDER/job.tag/(rt+".json")
        if dst.exists():
            check = pt.read(dst)
            if check["model"] != job.tag or check["input"] != s.ct.fingerprint([sample["views"][rt]]):
                raise ValueError("Previously measured subset differs")
            continue
        reader = ct.reader_for(rt)
        x = sample["views"][rt]
        base = job.generate(sample, "test", rt, smoke=True)["image"]
        references = []
        for img, field in zip(x.split(BATCH), obs.split(BATCH), strict=True):
            img, field = img.to(DEVICE), field.to(DEVICE)
            values = [shared.reader(ev.readout.statistics(shared, img, u)) for u in (field, -field)]
            references.append((.5*sum(values)).cpu())
        v = torch.cat(references)
        rows = []
        options = variants(part, rt)
        if "late" in options:
            control = dict(name="q90", v=v, tau=tau["q90"], strength=.6)
            late = job.generate(sample, "test", rt, late=control, smoke=True)["image"]
        for method in ("raw", *options):
            pictures, predictions = [], []
            for j in range(0, len(x), BATCH):
                sl = slice(j, j+BATCH)
                if method == "raw":
                    img = x[sl].to(DEVICE)
                elif method == "late":
                    img = late[sl].to(DEVICE)
                elif method.startswith("input_"):
                    img = assess.edit(method[6:], x[sl].to(DEVICE), v[sl].to(DEVICE), direct)
                else:
                    img = assess.edit(method, base[sl].to(DEVICE), v[sl].to(DEVICE), tau)
                if not img.isfinite().all() or img.min() < 0 or img.max() > 1:
                    raise ValueError("Invalid pilot image")
                pictures.append(img.cpu())
                predictions.append(assess.replay(img)[reader].argmax(1).cpu())
            pred = torch.cat(predictions)
            rows.append(dict(model=job.tag, route=rt, reader=reader, part=part, method=method, n=len(pred),
                             correct=int((pred == sample["y"]).sum()), outputs=s.ct.fingerprint(pictures),
                             predictions=s.json_hash(pred.tolist())))
        s.paths.write_once(dst, dict(model=job.tag, input=s.ct.fingerprint([x]), reference=s.ct.fingerprint([v]),
                                     weights=digest, rows=rows))
        print("smoke only", job.tag, rt, {r["method"]: r["correct"] for r in rows}, flush=True)


def run():
    spec = ex.setup()
    cal, data = ev.selection(spec, "test", False)
    idx = select_batches(data["ids"], data["y"].tolist())
    sample = ex.subset(data, idx)
    obs = ex.reference_field(data, "test")[idx]
    info = dict(profile="smoke_only", selected=idx, ids=sample["ids"], n=len(idx),
                parent=s.json_hash(s.read(DOC/"splits/test.json")), code=s.sha(__file__),
                frozen=s.json_hash(s.read(DOC/"test_plan.json")), train=False, field=s.ct.fingerprint([sample["field"]]),
                reference_field=s.ct.fingerprint([obs]), tasks=[list(job[:3])+[list(job[3])] for job in jobs()])
    s.paths.write_once(FOLDER/"protocol.json", info)
    assess = ev.score.Assess(spec, s.paths.classifier(spec, DEVICE), ex.READERS)
    for args in jobs():
        pilot(spec, cal, sample, obs, assess, *args)
        gc.collect()
        torch.cuda.empty_cache()
    merge(False)


def merge(local):
    cfg = pt.read(FOLDER/"protocol.json")
    test = pt.read(DOC/"splits/test.json")
    ids, idx = test["samples"], cfg["selected"]
    if (cfg["code"] != s.sha(__file__) or cfg["ids"] != [ids[i] for i in idx] or len(set(idx)) != 100
            or cfg["parent"] != s.json_hash(test) or cfg["frozen"] != s.json_hash(pt.read(DOC/"test_plan.json"))):
        raise ValueError("Pilot identities or selection protocol differ")
    summaries = []
    for part, group, level, routes in jobs():
        tag = ex.key(group, level)+("_single" if level == 120 else "")
        for rt in routes:
            record = pt.read(FOLDER/tag/(rt+".json"))
            rows = record["rows"]
            if [r["method"] for r in rows] != ["raw", *variants(part, rt)]:
                raise ValueError("Unexpected smoke controls")
            if local:
                packet = DOC/"measurements"/tag/part/rt
                done = pt.read(packet/"complete.json")
                if set(done["outputs"]) != {r["method"] for r in rows}:
                    raise ValueError("Method list differs from full run")
                cache = TEMP/"endpoints"/tag/part/(rt+".pt")
                if s.sha(cache) != done["cache"]:
                    raise ValueError("Image cache differs from final measurement")
                images = torch.load(cache, map_location="cpu", weights_only=True, mmap=True)
                scores = pt.records(packet, ids)
                for r in rows:
                    key = r["method"]
                    pred = scores[key][r["reader"]][idx].astype(int)
                    if (r["outputs"] != s.ct.fingerprint([images[key][idx]])
                            or r["predictions"] != s.json_hash(pred.tolist())
                            or r["correct"] != int((pred == scores[key]["label"][idx]).sum())):
                        raise ValueError(f"Small vs full mismatch at {tag}/{rt}/{key}")
                del images
            summaries.extend(rows)
    pt.write(FOLDER/"summary.csv", summaries)
    print("verified smoke only", len(summaries), "conditions", cfg["n"], "chips", "full comparison", local)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "verify"))
    if p.parse_args().action == "run":
        run()
    else:
        merge(True)
