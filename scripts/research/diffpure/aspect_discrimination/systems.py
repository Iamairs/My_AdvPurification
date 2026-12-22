"""Load a frozen decision rule without giving it any sample metadata."""
from pathlib import Path

from paths import OUT, json_hash, read, file_hash
from models import trained, protocol, SEEDS, MODES
from advpur.research.diffpure.aspect_discrimination.chain import Pipeline


def resolve_system(name, spec, base, device):
    if name in ("ddim", "zero"):
        return base, None, spec["classifier"]["sha256"]
    if name.startswith("proto_"):
        from prototype_bank import restore
        return restore(name, spec, base, device)
    if name.startswith("replica_"):
        from replicate import restore
        return restore(name, spec, base, device)
    if name.startswith("feature_"):
        from feature_only import restore
        return restore(name, spec, base, device)
    if name.startswith("tune_"):
        from adversarial_tune import restore
        return restore(name, spec, base, device)
    if name.startswith("extra_"):
        from extra import restore
        return restore(name, spec, base, device)
    kind, suffix = name.split("_", 1)
    mode, seed = suffix.rsplit("_", 1)
    net, adapter = trained(spec, base, kind, mode, int(seed), device)
    return net, adapter, file_hash(OUT/"models"/(name+".pt"))


def chain_for(name, spec, pur, base, device):
    net, adapter, digest = resolve_system(name, spec, base, device)
    return Pipeline(pur, net, zero=name=="zero", adapter=adapter).eval(), digest


def methods(spec):
    if read(OUT/"models"/"complete.json")["protocol"] != json_hash(protocol(spec)):
        raise ValueError("Changed training protocol")
    return ["ddim"] + [f"{kind}_{mode}_{seed}" for seed in SEEDS for kind in MODES for mode in MODES[kind]]
