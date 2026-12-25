"""Cross-reader and image fidelity audit of fixed/updated guidance on archived paired inputs."""
import copy
import sys
import time

import torch

from common import (DOC, OUT, atomic_json, begin, fetch, gpu_memory, json_hash, load, paths,
                    read, read_csv, reg, ro, save, sha, tr, valid, write_rows)
from audit_transport_geometry import mobile_classifier
from advpur.research.diffpure.reference_mechanism import feedback as fb, image_measures as im
from advpur.research.diffpure import trajectory_schedule as sched, layer_guidance

ROUTES = ("clean", "res8_pgd", "res8_autoattack", "mob8_pgd", "mob8_autoattack")
ROOT = OUT/"transfer"
DEST = DOC/"transfer"
PLANS = ("base", "ramp", "lag", "post", "live", "replay", "anchor", "flat", "ramp_matched", "late", "endpoint")


def readers(spec, device):
    cohort = read(paths.BASE/"transfer/protocol.json")
    if (json_hash(spec) != cohort["source"] or
            read(paths.BASE/"transfer.json")["protocol"] != json_hash(cohort) or
            len(set(cohort["ids"])) != 200 or cohort["noise"] != 9417):
        raise ValueError("Unexpected transfer cohort")
    if set(cohort["ids"]) & set(spec["ids"]["test"][:200]):
        raise ValueError("Cohort overlaps schedule pilot")
    archive = paths.ROOT/"docs/research/diffpure/layer_guidance/results/transfer_predictions.csv"
    prior = {(r["sample"], r["reader"], r["route"]): r for r in read_csv(archive)}
    mobile = mobile_classifier(paths.MOBILE, spec, cohort["cache"]["mob8"]["classifier_sha256"])
    return paths.classifier(spec, device), mobile.to(device).eval().requires_grad_(False), cohort, prior


def inputs(cohort, j):
    path = paths.BASE/"transfer"/f"{j:04d}.pt"
    if read(path.with_suffix(".json")) != [json_hash(cohort), sha(path)]:
        raise ValueError("Changed transfer source")
    d = torch.load(path, weights_only=True, map_location="cpu")
    if list(d["ids"]) != cohort["ids"][j:j+10]:
        raise ValueError("Transfer input order changed")
    return d


def heads(spec, device):
    train = fetch(spec, "train", "clean")
    info = read(DOC/"time_heads.json")
    if info["source"] != json_hash(spec) or info["train"] != json_hash(train["ids"]):
        raise ValueError("Learned time heads have changed")
    states = load(OUT/"time_heads.pt", json_hash(info))
    base = ro.SemanticReference(reg.select(train["stats"][:, 1]), train["deep"][:, 0])
    # Match the archived joint predictor for the first event, including its original batch size.
    models = [base.to(device)]
    for state in states[1:]:
        item = copy.deepcopy(base)
        item.load_state_dict(state, strict=True)
        models.append(item)
    return torch.nn.ModuleList(models).eval()


def rows(net, mobile, batch, route, name, z, targets, clean, base, teacher, prior):
    stats = im.measures(z, clean)
    stats["change"] = (z-base).flatten(1).square().mean(1).sqrt()*255
    h = tr.responses(net, z)[1]
    stats["cosine"] = torch.nn.functional.cosine_similarity(h, teacher)
    stats["resnet"] = net.backbone.fc(h).argmax(1)
    stats["mobile"] = mobile(z).argmax(1)
    target_stack = torch.stack(targets, 1)
    preds = net.backbone.fc(target_stack).argmax(-1)
    stats["reference"] = preds[:, 0]
    stats["last_reference"] = preds[:, -1]
    stats["switches"] = (preds[:, 1:] != preds[:, :-1]).sum(1)
    stats["reference_cos"] = torch.nn.functional.cosine_similarity(target_stack[:, -1], teacher)
    if not all(torch.isfinite(v).all() for v in stats.values()) or z.min() < 0 or z.max() > 1:
        raise ValueError(f"Bad measurement {name}")
    columns = {k: v.tolist() for k, v in stats.items()}
    result = []
    for i, sid in enumerate(batch["ids"]):
        label = int(batch["labels"][i])
        item = dict(method=name, route=route, sample=sid, label=label, **{k: v[i] for k, v in columns.items()})
        if name in ("raw", "ddim"):
            for reader in ("resnet", "mobile"):
                stored = prior[sid, reader, route]
                if int(stored["label"]) != label or int(stored[name]) != item[reader]:
                    raise ValueError(f"Baseline changed at {sid} {route} {reader} {name}")
        result.append(item)
    return result


@torch.no_grad()
def main(device, *requested):
    spec = begin(device, .12)
    net, mobile, cohort, prior = readers(spec, device)
    pur = paths.purifier(spec, device)
    models = heads(spec, device)
    assert len(models) == 20
    meta = dict(data=json_hash(cohort), train=read(DOC/"time_heads.json"), module=sha(fb.__file__),
                script=sha(__file__), metric=sha(im.__file__), edit=sha(layer_guidance.__file__),
                schedule=sha(sched.__file__), plans=list(PLANS), routes=list(ROUTES), batch=10,
                mobile=sha(paths.MOBILE), resnet=spec["classifier"]["sha256"], diffusion=spec["model"]["sha256"],
                seed=9417, device=device, torch=str(torch.__version__),
                levels={k: fb.levels(pur, k) for k in fb.PLANS}, transfer=fb.coefficients(pur))
    paths.write_once(DEST/"protocol.json", meta)
    identity = json_hash(meta)
    for name in (requested or PLANS):
        assert name in PLANS
        start = time.monotonic()
        output = []
        for j in range(0, len(cohort["ids"]), 10):
            path, key = ROOT/name/f"{j:04d}.pt", [identity, name, j]
            if not valid(path, key):
                data = inputs(cohort, j)
                clean = data["views"]["clean"]["x"].to(device)
                teacher = tr.responses(net, clean)[1]
                noise = torch.randn(clean.shape, device=device,
                                    generator=torch.Generator(device=device).manual_seed(cohort["noise"]+100*j))
                block, images, targets = [], {}, {}
                baseline = None
                if name != "base":
                    baseline = load(ROOT/"base"/f"{j:04d}.pt", [identity, "base", j])
                for rt in ROUTES:
                    x = data["views"][rt]["x"].to(device)
                    base = data["views"][rt]["z"].to(device)
                    if name == "base":
                        z, first, preds = fb.original(pur, net, models, x, noise)
                        torch.testing.assert_close(z, base, rtol=0, atol=0)
                        targets[rt] = [v.cpu() for v in preds]
                        images[rt] = first.cpu()
                        for tag, img in (("raw", x), ("ddim", z), ("first", first)):
                            block.extend(rows(net, mobile, data, rt, tag, img, preds[:1],
                                              clean, base, teacher, prior))
                    else:
                        cached = [v.to(device) for v in baseline["targets"][rt]]
                        z, preds = fb.edit(pur, net, models, x, noise, name,
                                           replay=cached if name == "replay" else None)
                        torch.testing.assert_close(preds[0], cached[0], rtol=1e-5, atol=1e-5)
                        images[rt] = z.cpu()
                        block.extend(rows(net, mobile, data, rt, name, z, preds,
                                          clean, base, teacher, prior))
                save(path, dict(rows=block, images=images, targets=targets), key)
                if j % 50 == 0:
                    print(name, j+10, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
            output.extend(load(path, key)["rows"])
        write_rows(DEST/f"{name}.csv", output)
        perf = dict(protocol=identity, seconds=round(time.monotonic()-start, 2), peak=gpu_memory(device))
        atomic_json(ROOT/name/"complete.json", perf)
        print(name, perf, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
