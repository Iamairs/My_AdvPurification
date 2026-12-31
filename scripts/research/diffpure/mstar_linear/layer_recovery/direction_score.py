"""Frozen, paired direction scoring. Views must have been generated without any readers."""
import os
from pathlib import Path
import sys
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT/"src"))
from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.mstar_linear import resources, inference
from advpur.research.diffpure.mstar_linear.cross_attack import engine, protocol as p
from advpur.research.diffpure.mstar_linear.layer_recovery import capture as c

from advpur.research.diffpure.mstar_linear.layer_recovery import direction as m
from advpur.research.diffpure.reference_mechanism.image_measures import measures
from advpur.common.config import resolve_path

TEMP = ROOT/"tmp/direction_v1"
REPLAY = dict(noise="noise100", blur="blur1", strong="first", single100="matched100")
STEPS = ["ddim%02d" % i for i in c.STEPS]


def load_images(key, meta):
    views = p.cached(TEMP/(key.replace("/", "_")+".pt"), dict(meta, key=key))
    a = views["raw"]
    for name in m.SHORT:
        views["unit_"+name] = m.step(a, views[name])
    return views


def features(nets, images, device):
    rows = []
    for batch in images.split(p.BATCH):
        a = batch.to(device)
        maps, pool, pred = c.taps(nets["resnet18"], a)
        values = dict(pixel=a, resnet18=pool[-1])
        values.update({f"L{i}": val for i, val in enumerate(maps, 1)})
        predictions = [pred]
        for key in p.READERS[1:]:
            values[key], logits = engine.descriptor(nets[key], key, a)
            predictions.append(logits.argmax(1))
        rows.append(dict(**values, pred=torch.stack(predictions, 1)))
    return {k:torch.cat([v[k] for v in rows]) for k in rows[0]}


def check(ref, source, attack, stage, pred):
    name = REPLAY.get(stage, stage)
    for i, key in enumerate(p.READERS):
        if source and source!=key:
            continue
        earlier = ref[key+"/"+attack]
        if name in earlier and "".join(map(str, pred[:, i].tolist())) != earlier[name]["original"]:
            raise ValueError(f"Replay failed {key} {attack} {name}")


def score(nets, key, clean, views, ref, device):
    source, attack = key.split("/")
    raw = features(nets, views["raw"], device)
    check(ref, source, attack, "raw", raw["pred"])
    fixed = {k:v.to(device) for k,v in clean["raw"].items()}
    previous = None
    first = None
    out = {}
    for stage in ["raw", *STEPS, *(s for s in views if s not in STEPS and s!="raw")]:
        y = raw if stage=="raw" else features(nets, views[stage], device)
        check(ref, source, attack, stage, y["pred"])
        entry = dict(pred=y["pred"].cpu(), maps={}, local={}, repeat={})
        entry["quality"] = {k:v.cpu() for k,v in measures(y["pixel"], fixed["pixel"]).items()}
        for name in y:
            if name=="pred" or stage=="raw":
                continue
            x, a, b = fixed[name], raw[name], y[name]
            stat = m.paired(x, a, b, clean[stage][name].to(device))
            entry["maps"][name] = {k:v.cpu() for k,v in stat.items()}
            if stage in STEPS[1:]:
                entry["local"][name] = {k:v.cpu() for k,v in m.local(x, previous[name], b).items()}
            if stage=="repeat":
                entry["repeat"][name] = m.agreement(a, first[name], b).cpu()
        if stage=="ddim01":
            first = y
        if stage in STEPS:
            previous = y
        out[stage] = entry
    return out


@torch.no_grad()
def run(bundle, device, policy):
    start = time.monotonic()
    data = bundle["test"]
    meta = resources.read_json(TEMP/"done.json")["identity"]
    if (meta["protocol"]!=file_hash(p.TABLES/"protocol.json") or meta["policy"]!=policy
            or meta["weights"]!=bundle["identity"]["weights"]["shared"]
            or any(file_hash(ROOT/k)!=v for k,v in meta["code"].items())):
        raise ValueError("Different inputs or generation code")
    train = bundle["train"].fingerprint
    cfg = bundle["cfg"]["classifier"]
    net, info = resources.load_classifier(cfg["checkpoint"], device, train["classes"], expected_data=train, settings=cfg)
    if info["sha256"]!=resources.READER:
        raise ValueError("Mismatched probe backbone")
    nets = engine.readers(bundle, net, device)
    ref = resources.read_json(p.TABLES/"predictions.json")
    output = resolve_path(bundle["cfg"]["linear_retraining"]["output"])/"direction_v1"
    identity = dict(views=meta, readers=bundle["identity"]["readers"], order=list(p.READERS),
                    code=engine.code(__file__, m.__file__, engine.__file__, measures.__code__.co_filename))
    raw_clean = load_images("clean", meta)
    torch.testing.assert_close(data.clean, raw_clean["raw"], rtol=0, atol=0)
    clean = {}
    for name, image in raw_clean.items():
        clean[name] = {k:v.cpu() for k,v in features(nets, image, device).items()}
        check(ref, None, "clean", name, clean[name]["pred"])
    p.stamped_save(output/"clean.pt", {k:v["pred"] for k,v in clean.items()}, identity)
    print("clean verified", len(clean), flush=True)
    for key in bundle["identity"]["groups"]:
        path = output/(key.replace("/", "_")+".pt")
        if path.is_file() and path.with_suffix(".json").is_file():
            p.cached(path, dict(identity, key=key))
            continue
        views = load_images(key, meta)
        torch.testing.assert_close(views["raw"], p.examples(bundle,*key.split("/"))[0], rtol=0, atol=0)
        record = score(nets, key, clean, views, ref, device)
        p.stamped_save(path, record, dict(identity,key=key))
        print(key, round(time.monotonic()-start,1), "s", torch.cuda.max_memory_allocated()//2**20, "MiB", flush=True)
    atomic_json(output/"done.json",dict(identity=identity, seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20, views=resources.read_json(TEMP/"done.json")["seconds"]))


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose one available GPU")
    torch.set_num_threads(3)
    cfg = resources.configuration()
    seed_everything(cfg["seed"])
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        run(p.load(cfg), torch.device("cuda:0"), dict(**policy, attention="math"))
