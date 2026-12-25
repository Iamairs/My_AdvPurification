"""Hold the original DDIM endpoints fixed and replace only the first-observation model."""
import os
import sys
import time

import torch

from common import (DOC, OUT, begin, evaluation, fetch, gpu_memory, json_hash, load, paths,
                    read, read_csv, reg, save, sha, tr, valid, write_rows)
import capacity_train as ct
import local_full as local
import matched_readers as fit
import pair_endpoints as original
from advpur.research.diffpure.reference_mechanism import conditioned, separate_observation, spectral

MODEL = 42026
READER = 2501
NAME = "large_varied_100_180"
MODES = ("single", "pair2")
ROOT = OUT/"capacity_endpoint"
DEST = DOC/"capacity_endpoint"


def readout(spec, device):
    settings = read(DOC/"matched_readers_capacity.json")
    config = read(DOC/f"capacity_{MODEL}_eval.json")
    if (settings["source"] != json_hash(spec) or settings["script"] != sha(fit.__file__) or
            settings["architecture"] != sha(fit.study.emb.__file__) or settings["fit"] != sha(fit.study.__file__)
            or settings["inputs"][f"capacity_{MODEL}_eval"] != json_hash(config)):
        raise ValueError("MLP configuration changed")
    saved = OUT/"matched_readers"/f"{NAME}_{MODEL}_{READER}.pt"
    state = load(saved, [json_hash(settings), NAME, MODEL, READER])["state"]
    model = fit.study.emb.Regression(1024)
    model.load_state_dict(state, strict=True)
    stats = load(ct.ROOT/"evaluation"/f"varied_{MODEL}_100_train.pt",
                 [json_hash(config), "varied", 100, "train"])
    source = fetch(spec, "train", "clean")
    if source["ids"] != stats["ids"] or settings["train"] != json_hash(stats["ids"]):
        raise ValueError("Training IDs do not match")
    x, y = reg.flat(stats["stats"]["clean"], "4"), source["deep"][:, 0]
    offset = y.mean(0)
    reader = conditioned.OrdinaryReadout(model.encoder, model.head, x.mean(0), x.std(0, unbiased=False),
                                         offset, (y-offset).square().mean().sqrt(), "4")
    metadata = dict(mlp=json_hash(settings), fit=sha(saved), model=MODEL, reader=READER, name=NAME)
    return reader.to(device).eval().requires_grad_(False), metadata


def build(spec, net, device):
    native = paths.purifier(spec, device)
    source = paths.purifier(spec, device)
    meta = read(DOC/"capacity.json")
    manifest = {r["mode"]: r for r in read_csv(DOC/f"capacity_{MODEL}_models.csv")}
    conf = read(DOC/f"capacity_{MODEL}_eval.json")
    if conf["models"] != json_hash(manifest) or conf["parent"] != json_hash(meta):
        raise ValueError("Unregistered model")
    path, key = ct.checkpoint(meta, "varied", MODEL, ct.STEPS)
    checkpoint = load(path, key)
    source.model.load_state_dict(checkpoint["ema"], strict=True)
    if (sha(path) != manifest["varied"]["sha256"] or checkpoint["step"] != ct.STEPS
            or ct.fingerprint(source.model.parameters()) != manifest["varied"]["ema"]):
        raise ValueError("Wrong denoising weights")
    del checkpoint
    reader, identity = readout(spec, device)
    identity.update(ema=manifest["varied"]["ema"], native=spec["model"]["sha256"],
                    classifier=spec["classifier"]["sha256"], extra_parameters=sum(p.numel() for p in source.model.parameters()))
    observer = conditioned.FirstObservation(source, net, reader)
    return separate_observation.SeparateObservation(observer, native).eval().requires_grad_(False), identity


@torch.no_grad()
def replay(model, x, eps, mode, image):
    calls = [0, 0]
    def count(k):
        def hook(*unused):
            calls[k] += 1
        return hook
    first = model.observer.purifier.model.register_forward_hook(count(0))
    second = model.purifier.model.register_forward_hook(count(1))
    try:
        actual = model(x, eps, paired=(mode == "pair2"))
    finally:
        first.remove()
        second.remove()
    if calls != [1+int(mode == "pair2"), 20]:
        raise ValueError(f"Unexpected forward calls {calls}")
    torch.testing.assert_close(image, actual, rtol=0, atol=0)


@torch.no_grad()
def main(device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    spec = begin(device, .12)
    net, mobile, transfer, _ = local.fi.readers(spec, device)
    other = torch.nn.Sequential(mobile[0], mobile[1][:-1]).eval()
    model, identity = build(spec, net, device)
    cohort = evaluation(spec)
    ids, y, views, field = local.sw.cases(spec, local.sw.cohort(spec, "test", device), transfer)
    source = read(local.DEST/"protocol.json")
    old = read(original.DEST/"protocol.json")
    # Validate the metadata of the existing images using their recorded device name.
    # All actual model and tensor placement uses this invocation's device.
    if (source != local.protocol(spec, source["device"], transfer, ids) or old["local"] != json_hash(source)
            or ids != cohort["ids"] or not torch.equal(y, cohort["y"]) or old["seeds"][0] != 772):
        raise ValueError("The fixed endpoint archive does not match")
    excluded = set(ids[:200]+transfer["ids"])
    outside = [sid for sid in ids if sid not in excluded]
    if json_hash(outside) != source["outside"]:
        raise ValueError("Different exclusion list")
    outside = set(outside)
    info = dict(local=json_hash(source), previous=json_hash(old), identity=identity, device=device,
                split=source["split"], outside=source["outside"], script=sha(__file__), torch=str(torch.__version__),
                code=sha(separate_observation.__file__), edit=sha(original.correction.__file__),
                observation=sha(conditioned.__file__), seed=772, methods=list(MODES), steps=10, strength=.6,
                batch=source["batch"], nfe=dict(single=21, pair2=22), deterministic=True)
    DEST.mkdir(exist_ok=True)
    paths.write_once(DEST/"protocol.json", info)
    expected = {(r["sample"], r["route"]): int(r[f"mlp_{READER}"])
                for r in read_csv(DOC/"matched_readers_capacity_items.csv")
                if r["method"] == NAME and int(r["model"]) == MODEL}
    if len(expected) != 3*len(ids):
        raise ValueError("Incomplete direct baseline")
    output, start = [], time.monotonic()
    for j in range(0, len(ids), info["batch"]):
        path, key = ROOT/f"{j:04d}.pt", [json_hash(info), j]
        sl = slice(j, j+info["batch"])
        if not valid(path, key):
            clean, eps = views["clean"][sl].to(device), field[sl].to(device)
            teacher, external = tr.responses(net, clean)[1], other(clean)
            stored = load(local.ROOT/f"{j:04d}.pt", [info["local"], j])["images"]
            images, records, clean_branch = {}, [], {}
            for route in local.ROUTES:
                mapped = local.sw.MAP.get(route)
                x = views[route][sl].to(device)
                base = (stored[route]["ddim"] if mapped is None else cohort[mapped][sl]).to(device)
                target = model.reference(x, eps)
                for mode in MODES:
                    vector = target if mode == "single" else (target+model.reference(x, -eps))*.5
                    predictions = net.backbone.fc(vector).argmax(1).tolist()
                    image = local.fi.layer_guidance.refine(net, base, vector, x.new_ones(len(x)),
                                                           steps=info["steps"], strength=info["strength"])
                    if route == "clean":
                        clean_branch[mode] = image
                    if j == 0 or j+info["batch"] >= len(ids):
                        replay(model, x, eps, mode, image)
                    metrics = local.fi.measurement(net, mobile, other, image, base, clean, teacher,
                                                   external, clean_branch[mode])
                    metrics["input_change"] = spectral.size(image-x).tolist()
                    images[route, mode] = image.cpu()
                    for i, sid in enumerate(ids[sl]):
                        checked = mode == "single" and mapped is not None
                        diff = int(checked and expected[sid, mapped] != predictions[i])
                        records.append(dict(sample=sid, label=int(y[i+j]), route=route, method=mode,
                                            reference=predictions[i], outside=int(sid in outside),
                                            **{k: v[i] for k, v in metrics.items()}, prior_disagreement=diff))
            save(path, dict(rows=records, images=images), key)
            if j % 200 == 0:
                print(j, round(time.monotonic()-start, 1), gpu_memory(device), flush=True)
        output.extend(load(path, key)["rows"])
    changes = sum(r["prior_disagreement"] for r in output)
    if len(output) != 2425*5*2 or changes > 3:
        raise ValueError(f"Check prediction replay or IDs ({changes}, {len(output)})")
    write_rows(DEST/"items.csv", output)
    print("verified", len(output), "rows", changes, "reference differences", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
