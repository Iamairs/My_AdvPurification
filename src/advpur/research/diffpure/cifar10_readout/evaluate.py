"""Evaluate both priors sequentially. No fitting on test inputs, attacks or predictions."""
from __future__ import annotations

import gc
import time

import torch

from ....common.artifacts import atomic_json, file_hash, json_hash
from ....common.models import classifier
from .. import layer_guidance
from ..mstar_linear import readout
from ..mstar_linear.resources import save_tensor, tensor_digest
from . import inputs, measure as m, observation as obs, prior, protocol as p

ROUTES = ("clean", *p.PRIMARY, *p.CACHED)


def stamp(cfg, train, test, info, net_info, policy, device):
    third = p.read(p.ROOT/"third_party/sources.json")
    return dict(scope="paired_fixed_input_CIFAR10_one_ResNet18", arithmetic=policy,
                device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                training=train.stamp(), test=test.stamp(), test_ids=test.ids,
                probe_ids=json_hash(train.ids[:500]), test_classes=test.fingerprint["classes"],
                classifier={k: net_info[k] for k in ("architecture", "sha256", "mean", "std", "model_spec")},
                settings=cfg["cifar_readout"], fixed=info,
                source_versions={a["name"]: a["commit"] for a in third if a["name"] in
                                 {"shared/autoattack", "shared/guided_diffusion", "diffpure"}},
                code=p.code(__file__, inputs.__file__, p.__file__, obs.__file__, prior.__file__,
                            m.__file__, m.e.__file__, m.pr.__file__, m.r.__file__, m.d.__file__,
                            obs.fg.__file__, m.image_measures.__file__, classifier.__file__, readout.__file__,
                            layer_guidance.__file__, obs.tr.__file__, obs.controls.__file__,
                            p.ROOT/p.CONFIG, p.ROOT/"configs/experiments/diffpure/cifar10_sde.yaml"))


def fields(settings, train, test, device):
    return {key: readout.fields(x, settings[key+"_seed"], settings["field_batch"], device)
            for key, x in (("fit", train.clean[:settings["probe_count"]]),
                           ("test", test.clean), ("repeat", test.clean))}


def record(folder, name, identity, values):
    path = folder/(name+".json")
    obj = dict(identity=json_hash(identity), digest=json_hash(values), values=values)
    if path.exists() and p.read(path) != obj:
        raise ValueError("Changed experiment identity or results at "+name)
    if not path.exists():
        atomic_json(path, obj)


def recover(folder, name, identity):
    item = p.read(folder/(name+".json"))
    if item["identity"] != json_hash(identity) or item["digest"] != json_hash(item["values"]):
        raise ValueError("Unverified result at "+name)
    return item["values"]


def fit_probes(net, observer, train, z, device, batch):
    if train.fingerprint["split"] != "train" or len(z) != 500:
        raise ValueError("Unexpected probe split")
    images, _, _ = obs.observe(observer, train.clean[:len(z)], z, device, batch, verify=True)
    features, _ = m.describe(net, images, device, batch)
    return m.probes(features, train.labels[:len(z)])


def score(net, observer, x, z, bank, device, batch, *, check=False):
    views = obs.observe(observer, x, z["test"], device, batch, verify=check)
    features, preds = m.decision(net, views, bank, device, batch)
    repeats = obs.observe(observer, x, z["repeat"], device, batch, repeat=True)
    second = m.mc_recheck(net, repeats, bank, device, batch)
    return (*views, features, preds, second)


def example_file(folder, tag, item):
    target = folder/("views_"+tag+".pt")
    # Only ten preselected indices per source, in original class order.
    sample = {k: item[0][k][:10].clone() for k in m.EXAMPLES}
    if target.exists():
        torch.testing.assert_close(sample, torch.load(target, map_location="cpu", weights_only=True),
                                   atol=0, rtol=0)
    else:
        save_tensor(target, sample)
    return dict(sha256=file_hash(target), pixels=tensor_digest(sample.values()))


def demonstrate(net, device, batch, tag, current, clean, test, bank, path):
    group = dict(predictions=current[4], repeat=current[5], guidance=m.guidance(clean, current, test.labels))
    group["quality"], group["flags"] = m.quality(clean, current, test.labels)
    group["correction"] = m.correction_effect(clean, current, test.labels)
    if tag in ("clean", *p.PRIMARY):
        group["illustrations"] = example_file(path, tag, current)
    if tag != "clean":
        delta = current[0]["raw"] - test.clean
        group["geometry"] = m.geometry(bank, clean, current, test.labels)
        group["projection"] = m.projection(delta, clean, current)
        group["controls"] = m.interventions(net, device, batch, bank, clean, current)
    return group


def show(name, route, item, y, started):
    lines = []
    for k in ("raw", "matched100", "first", "train_zero", "q140", "ddim01", "ddim20", "shared_guided"):
        values = [int((m.pr.decode(item["predictions"][k][h]) == y).sum()) for h in ("original", "probe")]
        lines.append(k+"="+"/".join(map(str, values)))
    print(name, route, "original/probe", *lines, f"{time.monotonic()-started:.1f}s", flush=True)


def run_prior(name, cfg, device, train, test, net, fixed, manifest):
    begin = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    folder = p.output(cfg)/name
    model, reader = prior.restore(cfg, train, net, name, device)
    settings = cfg["cifar_readout"]
    batch = settings["batch"]
    print(name, "full gradient check", flush=True)
    grad = prior.gradient_check(model, train, device)
    z = fields(settings, train, test, device)
    details = obs.calibration(model.purifier, train, fixed["train10"], z["fit"], device, batch)
    print(name, "calibration", details, "gradient", grad, flush=True)
    observer = obs.Observation(model, details, train.clean[:len(z["fit"])], device)
    identity = dict(manifest=json_hash(manifest), reader=reader, grad=grad, calibration=details,
                    fields={k: tensor_digest([v]) for k, v in z.items()},
                    names=list(obs.VIEWS), repeat=list(obs.REPEAT), sample=list(range(10)))
    if len(set(identity["fields"].values())) != 3:
        raise ValueError("Duplicate noise fields")
    print(name, "fit 500 clean readouts", flush=True)
    bank = fit_probes(net, observer, train, z["fit"], device, batch)
    identity["heads"] = {k: tensor_digest(v["heads"]["probe"]) for k, v in bank.items()}
    record(folder, "identity", manifest, identity)
    clean = score(net, observer, test.clean, z, bank, device, batch, check=True)
    for route in ROUTES:
        dest = folder/(route+".json")
        if dest.exists() and route != "clean":
            item = recover(folder, route, identity)
        else:
            current = clean if route == "clean" else score(net, observer, fixed[route], z, bank, device, batch)
            item = demonstrate(net, device, batch, route, current, clean, test, bank, folder)
            if item["predictions"]["raw"]["original"] != manifest["fixed"]["records"][route]["original"]:
                raise ValueError("Baseline changed")
            record(folder, route, identity, item)
            del current
        show(name, route, item, test.labels, begin)
    report = dict(stamp=json_hash(identity), seconds=round(time.monotonic()-begin, 2),
                  peak_mib=torch.cuda.max_memory_allocated(device)//2**20)
    if not (folder/"done.json").exists():
        atomic_json(folder/"done.json", report)
    print("completed", name, report, flush=True)


def run(cfg, device, policy, names):
    if not names or len(set(names)) != len(names) or not set(names) <= set(prior.NAMES):
        raise ValueError("Unknown prior list")
    train, test = (p.samples(cfg, key) for key in ("train", "test"))
    net, net_info = p.classifier(cfg, train, device)
    fixed, info = inputs.prepare(cfg, train, test, net, device, policy)
    manifest = stamp(cfg, train, test, info, net_info, policy, device)
    root = p.output(cfg)
    if (root/"manifest.json").exists() and p.read(root/"manifest.json") != manifest:
        raise ValueError("Inputs or evaluation code changed")
    atomic_json(root/"manifest.json", manifest)
    for name in names:
        run_prior(name, cfg, device, train, test, net, fixed, manifest)
        gc.collect()
        torch.cuda.empty_cache()
