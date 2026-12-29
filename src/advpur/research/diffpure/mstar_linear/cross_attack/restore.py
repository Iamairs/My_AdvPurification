"""Paired DDIM-20 images before and after existing, architecture-specific guidance."""
from __future__ import annotations

import time

import torch

from .. import first_geometry as fg, inference, specialist
from ..resources import read_json
from ..spatial import evidence, fit, protocol as spatial, reverse as rev
from . import engine as e, protocol as p, response as r

PHASES = ("shared", "direct75_120", "direct75_20", "spatial")
SPATIAL = ("local", "joint")
REFERENCE_SEEDS = {"train": (116010, 121010), "test": (126010, 131010)}


def assisted(name, reader):
    return name+"__"+reader


def eligible(name):
    if name == "spatial":
        return ()
    return (p.READERS[0], *inference.SPECIALISTS[name])


def targets(name, source):
    if source is None:
        return eligible(name)
    return (source,) if source in eligible(name) else ()


def stages(name, source=None):
    if name not in PHASES:
        raise ValueError("Unknown pre-trained route")
    if name == "spatial":
        return list(SPATIAL)
    base = list(fg.TRAJECTORY) if name == "shared" else [name]
    return base+[assisted(name,key) for key in targets(name,source)]


class Guided:
    def __init__(self, name, model, device):
        self.name = name
        self.model = model
        self.guides = {key:inference.load_specialist(key, device, shared=model, name=name)[0]
                       for key in inference.SPECIALISTS[name]}
        if ((model.actual,model.condition) != (100,180) or model.purifier.steps != 20 or
                any(m.training or any(v.requires_grad for v in m.parameters())
                    for m in (model, *self.guides.values()))):
            raise ValueError("Expected trained reader and complete DDIM chain")
        self.metadata = {k:v["sha256"] for k,v in read_json(inference.specialist_record(name))["readouts"].items()}

    def render(self, source, split):
        """Each comparison uses *one* base image. Only the attacked reader guides that image."""
        keys = targets(self.name, source)
        def batch(s, x, z):
            if self.name == "shared":
                start, middle, base = fg.tr.trajectory(self.model.purifier,x,z)
                images = dict(ddim01=start,ddim10=middle,ddim20=base)
            else:
                base = self.model.generate(x,z)
                images = {self.name:base}
            refs = {}
            if keys:
                pos, a = self.model.observe(x,z)
                neg, b = self.model.observe(x,-z)
                for key in keys:
                    if key == p.READERS[0]:
                        target = (a+b)*.5
                        logits = self.model.classifier.backbone.fc(target)
                        corrected = self.model.correct(base,target)
                    else:
                        guide = self.guides[key]
                        target = (guide.predict(pos)+guide.predict(neg))*.5
                        logits = specialist.logits(key,guide.classifier,target)
                        corrected = guide.correct(base,target)
                    if not logits.isfinite().all() or (corrected-base).abs().max() > 6/255+1.e-6:
                        raise ValueError("Invalid paired correction")
                    refs[key] = logits.argmax(1).byte()
                    images[assisted(self.name,key)] = corrected
            return images,refs
        return batch


class Spatial:
    def __init__(self, model, bundle, fields, policy, device):
        self.pur = model.purifier
        self.fields = fields
        self.device = device
        cfg, ident = bundle["cfg"], bundle["identity"]["train"]
        self.gain = ident["training_gain"]
        self.calibration, meta = fit.local_record(cfg, ident)
        spec = fit.settings(self.pur,ident,meta,policy)
        self.updates = {key:fit.load_update(spatial.root(cfg),spec,key,device) for key in SPATIAL}
        self.board = rev.Schedule(self.pur.process,rev.LEVEL)
        self.metadata = dict(calibration=meta["model"], fields={k:list(v) for k,v in REFERENCE_SEEDS.items()},
                             steps=len(self.board.grid),level=rev.LEVEL)
        if len(self.board.grid) != 20:
            raise ValueError("Expected all 20 spatial updates")

    def render(self, source, split):
        def batch(s,x,z):
            refs = [self.fields[split+str(k)][s].to(self.device) for k in (0,1)]
            maps = rev.context(self.pur,x,refs,self.gain,self.calibration)
            imgs = {key:rev.trajectory(self.pur,update,self.board,x,z,maps) for key,update in self.updates.items()}
            return imgs, {}
        return batch


def quality(data, clean, x, original):
    delta = x-original
    values = {}
    for name, image in data["images"].items():
        base = clean["images"][name]
        change = image-base
        gain, ratio = r.projection(delta,change)
        bias = r.projection(delta,base-original)[0]
        raw = r.projection(delta,image-original)[0]
        valid = r.norm(delta)>0
        torch.testing.assert_close((gain+bias)[valid],raw[valid],atol=2.e-4,rtol=1.e-5)
        values[name] = dict(nonzero=valid,gain=gain,ratio=ratio,bias=bias,error=raw,length=r.norm(change))
    return values


@torch.no_grad()
def run(bundle, device, policy, phase):
    start = time.monotonic()
    cfg, train, test = bundle["cfg"],bundle["train"],bundle["test"]
    root = p.folder(cfg)/phase
    model, net = inference.load_trained("shared" if phase == "spatial" else phase,device)
    readers = e.readers(bundle,net,device)
    fields = dict(train=p.field(train.clean,fg.TRAIN_SEED,device),test=p.field(test.clean,p.TEST_SEED,device))
    if phase == "spatial":
        for role,seeds in REFERENCE_SEEDS.items():
            for i,seed in enumerate(seeds):
                fields[role+str(i)] = p.field(bundle[role].clean,seed,device)
        process = Spatial(model,bundle,fields,policy,device)
    else:
        process = Guided(phase,model,device)
    stamp = e.stamp(bundle,phase,policy,device,fields,__file__,r.__file__,rev.__file__,fit.__file__,
                    evidence.__file__,spatial.__file__,stages=stages(phase),details=process.metadata,
                    penalty=fg.PENALTY)
    print("fitting clean linear heads", phase,len(train),stages(phase),flush=True)
    bank = e.baseline(readers,train,device)
    training = e.collect(readers,train.clean,fields["train"],process.render(None,"train"),device)
    if training["stages"] != stages(phase):
        raise ValueError("Unexpected training stages")
    bank.update(e.models(training,train.labels))
    del training
    clean = e.collect(readers,test.clean,fields["test"],process.render(None,"test"),device,
                      reference=test.clean,keep_images=True)
    normal = e.evaluate(readers,clean,clean,bank,test.labels,extra=dict(reference=clean["aux"]))
    e.record(root,stamp,e.describe(bank,stages(phase)))
    clean_path = e.filename(root)
    if clean_path.with_suffix(".json").exists():
        torch.testing.assert_close(e.restore(clean_path,stamp),normal,atol=0,rtol=0)
    else:
        e.persist(clean_path,stamp,normal)
    for key in readers:
        e.report(root,key,"clean",normal,test.labels,start,stages(phase,key))
    for source,attack in e.routes():
        path = e.filename(root,source,attack)
        instant = time.monotonic()
        if path.with_suffix(".json").exists():
            item = e.restore(path,stamp)
        else:
            x,_ = p.examples(bundle,source,attack)
            data = e.collect(readers,x,fields["test"],process.render(source,"test"),device,
                             reference=test.clean,keep_images=True)
            if data["stages"] != stages(phase,source) or set(data["aux"]) != set(targets(phase,source)):
                raise ValueError("Unexpected guided evaluation stages")
            extra = dict(reference=data["aux"], response=quality(data,clean,x,test.clean))
            item = e.evaluate(readers,data,clean,bank,test.labels,extra=extra)
            item = e.persist(path,stamp,item)
            del data
        e.report(root,source,attack,item,test.labels,instant,stages(phase,source))
    print("completed",phase,round(time.monotonic()-start,1),"seconds",flush=True)
