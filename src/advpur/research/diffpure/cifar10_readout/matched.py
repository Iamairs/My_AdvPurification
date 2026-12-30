"""Post-hoc reference substitution with identical DDIM images and correction rule."""
from __future__ import annotations

import gc
import time
from collections import defaultdict

import torch

from ....common.artifacts import atomic_json, json_hash
from ..mstar_linear import readout
from ..mstar_linear.resources import save_tensor, tensor_digest
from . import evaluate as ev, inputs, measure as m, observation as obs, prior, protocol as p

ROUTES = ("clean", *p.PRIMARY)


def settings_of(settings):
    if (settings["actual"], settings["condition"]) != (100,180):
        raise ValueError("Only the prespecified 100/180 observation can be replaced")
    return dict(settings, condition=100)


def train_model(root, parent, original, train, device):
    if train.fingerprint["split"] != "train" or len(train) != 2334:
        raise ValueError("No test training")
    folder = root/"matched_reference"
    source = original["reader"]
    params = settings_of(source["identity"]["settings"])
    spec = dict(source["identity"], settings=params, parent=source["sha256"], code_extra=p.code(__file__))
    if not (folder/"reader.json").exists():
        h, y, fields = readout.descriptors(parent.purifier, parent.classifier, train.clean, params, device)
        if fields != source["field"] or tensor_digest([y]) != source["targets"]:
            raise ValueError("Not using identical noise or regression targets")
        reader, trace = readout.regress(h, y, params)
        sha = save_tensor(folder/"reader.pt", dict(identity=spec, reader=reader.state_dict(), trace=trace))
        atomic_json(folder/"reader.json", dict(identity=spec, trace=trace, sha256=sha, field=fields,
                                              observations=tensor_digest([h]), targets=tensor_digest([y])))
    reader = readout.load_readout(folder, spec, device)
    model = readout.LinearRestore(parent.purifier, parent.classifier, reader, 100, 100)
    return model.eval().requires_grad_(False), p.read(folder/"reader.json")


@torch.no_grad()
def compare(original, matched, images, z, device, batch, *, check=False):
    """The two branches literally reuse the same floating-point base image."""
    if (original.classifier is not matched.classifier or original.purifier is not matched.purifier
            or images.shape != z.shape):
        raise ValueError("Expected the same frozen classifier, U-Net, images and random draw")
    net = original.classifier
    decisions = defaultdict(list)
    generated = defaultdict(list)
    for s in obs.slices(len(images), batch):
        x, draw = images[s].to(device), z[s].to(device)
        base = original.generate(x, draw)
        generated["ddim20"].append(base.cpu())
        decisions["ddim20"].append(net(base).argmax(1).cpu())
        for name, model in (("strong", original), ("matched", matched)):
            positive = model.reference(x, draw)
            ref = .5*(positive + model.reference(x, -draw))
            corrected = model.correct(base, ref)
            if (not corrected.isfinite().all() or (corrected-base).abs().max() > 6/255+2.e-6
                    or corrected.min() < 0 or corrected.max() > 1):
                raise ValueError("Invalid corrected image")
            if check and s.start == 0:
                torch.testing.assert_close(model(x, draw), corrected, atol=0, rtol=0)
            decisions[name+"_single"].append(net.backbone.fc(positive).argmax(1).cpu())
            decisions[name+"_target"].append(net.backbone.fc(ref).argmax(1).cpu())
            decisions[name+"_guided"].append(net(corrected).argmax(1).cpu())
            generated[name+"_guided"].append(corrected.cpu())
    return ({k:m.pr.encode(torch.cat(v)) for k,v in decisions.items()},
            {k:torch.cat(v) for k,v in generated.items()})


def verify(pred, baseline):
    target = baseline["shared_guided"]
    if (pred["ddim20"] != baseline["ddim20"]["original"] or pred["strong_target"] != target["target"]
            or pred["strong_single"] != target["single"] or pred["strong_guided"] != target["original"]):
        raise ValueError("Failed to replay the original reference or image decisions")


def score(outputs, truth, pred, y):
    rows = {}
    for key, x in outputs.items():
        quality = m.rgb_metrics(x, truth)
        rows[key] = dict(image=tensor_digest([x]), correct=int((m.pr.decode(pred[key]) == y).sum()),
                         **{k:m.mean(v) for k,v in quality.items()})
    return rows


def run(cfg, device, policy):
    train, test = (p.samples(cfg, key) for key in ("train","test"))
    net, info = p.classifier(cfg, train, device)
    fixed, verified = inputs.prepare(cfg, train, test, net, device, policy)
    root = p.output(cfg)
    manifest = p.read(root/"manifest.json")
    if manifest != ev.stamp(cfg, train, test, verified, info, policy, device):
        raise ValueError("Cannot reproduce evaluation settings")
    settings = cfg["cifar_readout"]
    z = ev.fields(settings, train, test, device)
    for name in prior.NAMES:
        start = time.monotonic()
        folder = root/name
        parent = ev.recover(folder, "identity", manifest)
        if (parent["fields"] != {k:tensor_digest([v]) for k,v in z.items()}
                or p.read(folder/"done.json")["stamp"] != json_hash(parent)):
            raise ValueError("Unverified original observations")
        model, reader = prior.restore(cfg, train, net, name, device)
        if reader != parent["reader"]:
            raise ValueError("Mismatched previous readout")
        matched, weights = train_model(folder, model, parent, train, device)
        grad = prior.gradient_check(matched, train, device)
        identity = dict(parent=json_hash(parent), settings=weights, grad=grad, code=p.code(__file__))
        dest = folder/"matched_reference"
        ev.record(dest, "identity", parent, identity)
        print(name, "matched reference", weights["trace"][-1], grad, flush=True)
        for route in ROUTES:
            old = ev.recover(folder, route, parent)
            x = test.clean if route == "clean" else fixed[route]
            record = {}
            for tag, draw in (("predictions","test"), ("repeat","repeat")):
                pred, imgs = compare(model, matched, x, z[draw], device, settings["batch"], check=route=="clean")
                verify(pred, old[tag])
                if tag == "predictions":
                    saved = torch.load(folder/("views_"+route+".pt"), map_location="cpu", weights_only=True)
                    for a,b in (("ddim20","ddim20"),("strong_guided","shared_guided")):
                        torch.testing.assert_close(imgs[a][:10], saved[b], rtol=0, atol=0)
                record[tag] = dict(decisions=pred, quality=score(imgs, test.clean, pred, test.labels))
                print(name, route, tag, {k:int((m.pr.decode(v)==test.labels).sum()) for k,v in pred.items()},
                      f"{time.monotonic()-start:.1f}s", flush=True)
            ev.record(dest, route, identity, record)
        del model, matched
        gc.collect()
        torch.cuda.empty_cache()
