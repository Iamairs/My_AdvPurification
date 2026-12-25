"""Cross-reader verification with one frozen ResNet reference on the archived five routes."""
import os
import sys
import time

import torch

from common import (DOC, OUT, begin, evaluation, gpu_memory, json_hash, load, paths, read,
                    read_csv, save, sha, tr, valid, write_rows)
import classifier_swap as sw
import full_images as fi
import local_images as local
from advpur.research.diffpure.reference_mechanism import feedback

ROOT = OUT/"local_full"
DEST = DOC/"local_full"
ROUTES = sw.tf.ROUTES
EDITS = {name: local.PLANS[name] for name in ("raw_15", "end_06")}
METHODS = ("raw", "ddim", "generated", *EDITS)


def protocol(spec, device, transfer, ids):
    source = read(fi.DEST/"protocol.json")
    if (source != fi.protocol(spec, device, transfer, ids)
            or read(fi.DEST/"mlp.json")["protocol"] != json_hash(source)):
        raise ValueError("Incompatible full-image protocol")
    cohort = read(DOC/"local_images.json")
    if (cohort["script"] != sha(local.__file__) or cohort["reader"] != fi.MODEL
            or cohort["edit"] != sha(fi.layer_guidance.__file__) or cohort["steps"] != 10
            or any(cohort["plans"][k] != list(v) for k, v in EDITS.items())):
        raise ValueError("Changed image correction protocol")
    return dict(parent=json_hash(source), local=json_hash(cohort), script=sha(__file__), cache=sha(sw.__file__),
                full=sha(fi.__file__), split=source["split"], outside=source["remain"], device=device,
                routes=list(ROUTES), methods=list(METHODS), reader=fi.MODEL, scheduled="B3",
                edits={k: list(v) for k, v in EDITS.items()}, steps=cohort["steps"], batch=fi.BS,
                deterministic=True, torch=str(torch.__version__), noise_seed=source["seed"])


def check_overlap(row, original):
    keys = ("sample", "label", "reference", "resnet", "mobile", "png_resnet", "png_mobile", "outside")
    if any(str(row[k]) != original[k] for k in keys):
        raise ValueError(f"Different shared classification at {row['sample']}, {row['route']}")
    for k in ("ssim", "rmse", "paired_rms", "bright_iou", "edge_cos", "cos_mobile", "cos_resnet"):
        if abs(row[k]-float(original[k])) > 1e-5:
            raise ValueError(f"Inconsistent paired measurements for {k}")


def batch_rows(j, meta, net, mobile, mobile_features, new, data, views, noise, held, history):
    device = meta["device"]
    sl = slice(j, j+fi.BS)
    clean, eps = views["clean"][sl].to(device), noise[sl].to(device)
    teacher, external = tr.responses(net, clean)[1], mobile_features(clean)
    saved = load(fi.ROOT/"mlp"/f"{j:04d}.pt", [meta["parent"], "mlp", j])["images"]
    rows, images = [], {}
    for route in ROUTES:
        raw = views[route][sl].to(device)
        target = new.reference(raw, eps)
        ref = net.backbone.fc(target).argmax(1).tolist()
        mapped = sw.MAP.get(route)
        if mapped is None:
            state = feedback.initial(new.purifier, raw, eps)
            ddim = ((new.purifier._reverse(state)+1)*.5).clamp(0, 1)
            generated = fi.ex.conditioned.guide_from_reference(new.purifier, net, raw, eps, target, "B3")
        else:
            ddim, generated = data[mapped][sl].to(device), saved[mapped].to(device)
        if j == 0 or j+fi.BS >= len(data["ids"]):
            replay = new.purify(raw, eps, "B3")
            torch.testing.assert_close(replay, generated, rtol=0, atol=0)
        sources = dict(raw=raw, ddim=ddim, generated=generated)
        for key, (initial, strength) in EDITS.items():
            sources[key] = fi.layer_guidance.refine(net, sources[initial], target, raw.new_ones(len(raw)),
                                                    steps=meta["steps"], strength=strength)
        if route == "clean":
            clean_outputs = sources
        images[route] = {k: v.cpu() for k, v in sources.items() if k != "raw" and (k in EDITS or mapped is None)}
        for method, z in sources.items():
            measures = fi.measurement(net, mobile, mobile_features, z, raw, clean, teacher,
                                      external, clean_outputs[method])
            measures["linf"] = ((z-raw).abs().flatten(1).amax(1)*255).tolist()
            for i, sid in enumerate(data["ids"][sl]):
                row = dict(sample=sid, route=route, method=method, label=int(data["y"][i+j]),
                           outside=int(sid in held), reference=ref[i], **{k: v[i] for k, v in measures.items()})
                if mapped is not None and method in ("generated", "ddim"):
                    old = history[method, sid, mapped]
                    if method == "ddim":
                        old = dict(old, reference=history["generated", sid, mapped]["reference"])
                    check_overlap(row, old)
                rows.append(row)
    return dict(rows=rows, images=images)


@torch.no_grad()
def main(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    spec = begin(device, .12)
    net, mobile, transfer, _ = fi.readers(spec, device)
    mobile_features = torch.nn.Sequential(mobile[0], mobile[1][:-1]).eval()
    pur = paths.purifier(spec, device)
    reader = fi.ex.restore(spec, fi.MODEL).to(device)
    new = fi.ex.conditioned.FirstObservation(pur, net, reader).eval()
    data = evaluation(spec)
    ids, y, views, noise = sw.cases(spec, sw.cohort(spec, "test", device), transfer)
    if ids != data["ids"] or not torch.equal(y, data["y"]):
        raise ValueError("Fixed route order or labels changed")
    meta = protocol(spec, device, transfer, ids)
    excluded = set(ids[:200]+transfer["ids"])
    held = [sid for sid in ids if sid not in excluded]
    if len(held) != 2025 or json_hash(held) != meta["outside"]:
        raise ValueError("Changed outside subset")
    held = set(held)
    DEST.mkdir(parents=True, exist_ok=True)
    paths.write_once(DEST/"protocol.json", meta)
    identity = json_hash(meta)
    history = {(name, r["sample"], r["route"]): r
               for name, file in (("ddim", "ddim"), ("generated", "mlp"))
               for r in read_csv(fi.DEST/f"{file}.csv")}
    output, start = [], time.monotonic()
    for j in range(0, len(ids), fi.BS):
        path, key = ROOT/f"{j:04d}.pt", [identity, j]
        if not valid(path, key):
            result = batch_rows(j, meta, net, mobile, mobile_features, new, data, views, noise, held, history)
            save(path, result, key)
            if j % 200 == 0:
                print(j+fi.BS, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
        output.extend(load(path, key)["rows"])
    if len(output) != len(ids)*len(ROUTES)*len(METHODS):
        raise ValueError("Incomplete image measurements")
    write_rows(DEST/"items.csv", output)
    print("verified", len(output), "rows", gpu_memory(device), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
