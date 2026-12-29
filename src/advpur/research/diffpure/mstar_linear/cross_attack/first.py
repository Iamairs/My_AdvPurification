"""Predeclared contrasts, independent noise and paired interventions on four frozen representations."""
from __future__ import annotations

import time
import torch

from .. import first_controls as controls, first_geometry as fg, inference, sampled
from ..resources import read_json, tensor_digest
from . import engine as e, probes as pr, protocol as p, response as r

STAGES = r.PRIMARY+r.EXTRA


def replay(bundle, reader, observer, models, device, arithmetic, z):
    old = read_json(inference.RECORDS/"first_geometry/protocol.json")
    previous = read_json(inference.RECORDS/"first_geometry/sweep.json")
    key = p.READERS[0]
    prior = bundle["prior"]
    seed = sampled.settings(bundle["cfg"])["seed"]
    field = p.field(prior.clean, seed, device)
    params = old["protocol"]
    if (params["arithmetic"] != arithmetic or tensor_digest([z]) != params["train_field"]
            or tensor_digest([field]) != params["test_field"]):
        raise ValueError("Replay fields differ")
    inp, _, _ = p.fetch(bundle["archive"], prior, key, sampled.PGD, bundle["identity"]["readers"][key])
    stages = ("raw","noise100","weak","train_zero","first")
    counts = {}
    for group, values in (("clean", prior.clean), ("pgd", inp)):
        data = e.collect({key:reader}, values, field, observer.render(stages), device)
        for name in stages:
            orig = data["logits"][name,key].argmax(1)
            probe = pr.scores(data["features"][name,key], models[name,key]).argmax(1)
            for head, pred, tag in (("original_head", orig, "fc"), ("decisions", probe, "probe")):
                recorded = (previous["decisions"][name][tag+"_"+group] if name == "train_zero"
                            else old[head][name][group])
                if pr.encode(pred) != recorded:
                    raise ValueError(f"Pre-existing {group}/{name}/{head} not reproduced")
                counts[group+"/"+name+"/"+tag] = int((pred == prior.labels).sum())
    print("replayed", len(counts)*len(prior), "prior decisions exactly", flush=True)
    return counts


def diagnostic_pixel(train):
    x = train.clean.flatten(1)
    d = (train.observed-train.clean).flatten(1)
    return dict(clean=pr.ridge(x,train.labels), delta=pr.ridge(d,train.labels))


def pixel_predictions(models, x, clean):
    results = {}
    for tag, value in (("clean",x), ("delta",x-clean)):
        results[tag] = fg.scores(models[tag], value.flatten(1)).argmax(1).byte()
    return results


def other_field(data, clean, model, y, key):
    result = {}
    for stage in r.REPEAT:
        pair = (stage, key)
        pred = pr.scores(data["features"][pair],model[pair])
        row = dict(probe=pred.argmax(1).byte(), original=data["logits"][pair].argmax(1).byte())
        if stage in ("first","train_zero"):
            row["retrieved"] = controls.identity_hits(clean["features"][pair], data["features"][pair], y)
        result[stage] = row
    return result


@torch.no_grad()
def run(bundle, device, policy):
    start = time.monotonic()
    train, alt, test = (bundle[k] for k in ("train", "alt", "test"))
    root = p.folder(bundle["cfg"])/"first"
    shared, net = inference.load_trained("shared", device)
    if (shared.actual,shared.condition) != (100,180) or any(t.requires_grad for t in shared.parameters()):
        raise ValueError("Expected frozen shared weights")
    readers = e.readers(bundle, net, device)
    gain = bundle["identity"]["train"]["training_gain"]
    observer = r.Observation(shared.purifier, gain, train.clean, device)
    z = {name:p.field(chips.clean, seed, device) for name, chips, seed in
         (("train",train,fg.TRAIN_SEED),("alt",alt,p.ALT_SEED),
          ("test",test,p.TEST_SEED),("repeat",test,p.SECOND_SEED))}
    identity = e.stamp(bundle, "first", policy, device, z, __file__, r.__file__, controls.__file__,
                       stages=list(STAGES), repeat=list(r.REPEAT), penalty=fg.PENALTY,
                       low=observer.low, calibrated=observer.zero, high=observer.high)
    measured = observer.render(STAGES, save=True)
    independent = observer.render(r.REPEAT)
    print("training descriptors", len(train), len(alt), len(readers), flush=True)
    training = e.collect(readers, train.clean, z["train"], observer.render(STAGES), device)
    alternate = e.collect(readers, alt.clean, z["alt"], observer.render(r.PRIMARY), device)
    pgd = e.collect(readers, train.observed, z["train"], observer.render(("raw","train_zero","first")), device)
    models = e.models(training,train.labels,alternate=(alternate,alt.labels),pgd=pgd,diagnostics=r.PRIMARY)
    del training, alternate, pgd
    check = replay(bundle,net,observer,models,device,policy,z["train"])
    pixel = diagnostic_pixel(train)
    clean = e.collect(readers,test.clean,z["test"],measured,device,reference=test.clean,keep_images=True)
    repeated = e.collect(readers,test.clean,z["repeat"],independent,device)
    normal = e.evaluate(readers,clean,clean,models,test.labels,extra=dict(
        repeat={k:other_field(repeated,clean,models,test.labels,k) for k in readers},
        pixel=pixel_predictions(pixel,test.clean,test.clean)))
    del repeated
    e.record(root,identity,e.describe(models,STAGES),replay=check)
    normal_path = e.filename(root)
    if normal_path.with_suffix(".json").exists():
        restored = e.restore(normal_path,identity)
        torch.testing.assert_close(normal,restored,rtol=0,atol=0)
    else:
        e.persist(normal_path,identity,normal)
    for key in readers:
        e.report(root,key,"clean",normal,test.labels,start,r.PRIMARY)
    for source,attack in e.routes():
        path = e.filename(root,source,attack)
        instant = time.monotonic()
        if path.with_suffix(".json").exists():
            item = e.restore(path,identity)
        else:
            x, archived = p.examples(bundle,source,attack)
            data = e.collect(readers,x,z["test"],measured,device,reference=test.clean,keep_images=True)
            raw = data["logits"]["raw",source].argmax(1)
            repeat = e.collect({source:readers[source]},x,z["repeat"],independent,device)
            delta = x-test.clean
            extra = dict(archived=archived.byte(), mismatch=archived != raw, pixel=pixel_predictions(pixel,x,test.clean),
                         repeat=other_field(repeat,clean,models,test.labels,source),
                         response=r.diagnostics(delta,clean,data,observer),
                         interventions=r.compare(source, readers[source], models["first",source], clean,data,
                                                 delta,test.labels,device),
                         retrieve={name:controls.identity_hits(clean["features"][name,source],
                                   data["features"][name,source],test.labels) for name in ("raw","first","train_zero")})
            item = e.evaluate(readers,data,clean,models,test.labels,extra=extra)
            if (not torch.equal(extra["interventions"]["pred"]["feature_actual"],
                                item["stages"]["first"]["readers"][source]["pred"]["probe"])
                    or int((~extra["response"]["nonzero"]).sum()) !=
                    bundle["identity"]["groups"][source+"/"+attack]["zero"]):
                raise ValueError("Wrong paired condition")
            item = e.persist(path,identity,item)
            del data,repeat
        e.report(root,source,attack,item,test.labels,instant,r.PRIMARY)
    print("completed", root.name, round(time.monotonic()-start,1), "seconds", flush=True)
