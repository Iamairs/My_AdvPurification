"""Exploratory control: hold the 100/100 target fixed, remove just the reverse generator."""
from __future__ import annotations

from time import monotonic

import torch

from .....common.artifacts import file_hash, json_hash
from ...layer_guidance import refine
from ...mstar_linear.resources import save_tensor, tensor_digest
from .. import evaluate as previous, measure as m, protocol as p
from . import evaluate as ev, fit


def correct(net, base, target):
    return refine(net, base, target, base.new_ones(len(base)), steps=10, strength=.6)


@torch.no_grad()
def apply(net, base, target, batch):
    moved = torch.cat([correct(net, x, h) for x, h in zip(base.split(batch), target.split(batch), strict=True)])
    ev.finite_images({"corrected": moved}, base.shape)
    diff = (moved-base).abs()
    if diff.max() > 6/255+2.e-6:
        raise ValueError("Control exceeded the image correction budget")
    return moved, float(diff.max()*255), float(diff.mean()*255)


@torch.no_grad()
def run(cfg):
    start = monotonic()
    folder = fit.root(cfg)/"evaluation"
    meta = p.read(folder/"manifest.json")
    test = p.samples(cfg, "test")
    net, info = p.classifier(cfg, test, "cpu")
    fixed, records = ev.fixed_inputs(cfg, net, test, "cpu")
    if (meta["test_ids"] != test.ids or meta["raw"] != records or meta["classifier"]["sha256"] != info["sha256"]
            or meta["code"] != ev.source() or meta["training"]["config"] != cfg["cifar_levels"]):
        raise ValueError("Control must use the original inputs and correction code")
    batch = 20
    identity = dict(parent=json_hash(meta), scope="post_hoc_generator_ablation", device="cpu", batch=batch,
                    code=p.code(__file__), threads=torch.get_num_threads(), torch=str(torch.__version__))
    previous.record(folder, "endpoint", meta, identity)
    for draw in ev.DRAWS:
        matched = previous.recover(folder, ev.token("ddim", 180, draw), meta)
        path = folder/("anchors_"+draw+".pt")
        if file_hash(path) != matched["files"][path.name]:
            raise ValueError("Wrong target or 180 base")
        anchor = torch.load(path, map_location="cpu", weights_only=True)
        routes, examples = {}, {}
        for route in ev.ROUTES:
            base = anchor[route]["base180"]
            h = anchor[route]["target100"]
            paired = matched["routes"][route]
            if tensor_digest([base]) != paired["images"]["ddim"]:
                raise ValueError("Wrong anchor image")
            out, bound, mean = apply(net, fixed[route], h, batch)
            replay, _, _ = apply(net, base, h, batch)
            pred = m.pr.encode(torch.cat([net(x).argmax(1) for x in out.split(batch)]))
            check = m.pr.encode(torch.cat([net(x).argmax(1) for x in replay.split(batch)]))
            if check != paired["pred"]["ref100"]:
                raise ValueError("CPU replay of the original guided 180 decisions changed")
            if route == "clean":
                clean = {"direct": out}
            metrics = ev.score({"direct": out}, test.clean, None if route == "clean" else clean)
            routes[route] = dict(pred=pred, target=tensor_digest([h]), label=m.pr.encode(net.backbone.fc(h).argmax(1)),
                                 quality=metrics["direct"], max_change=bound, mean_change=mean,
                                 replay180=check, image=tensor_digest([out]))
            if draw == "test":
                ids = [i for i in range(10) if route == "clean" or route == p.PRIMARY[i % 3]]
                examples[route] = out[ids].clone()
            print(draw, route, int((m.pr.decode(pred) == test.labels).sum()), "of 200",
                  f"{monotonic()-start:.1f}s", flush=True)
        files = {}
        if examples:
            files["endpoint.pt"] = save_tensor(folder/"endpoint.pt", examples)
        previous.record(folder, "endpoint_"+draw, identity, dict(routes=routes, files=files))
