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
    if name.startswith("reference_"):
        from reference_eval import restore
        from advpur.research.diffpure.aspect_discrimination.reference import ReferenceChain
        net,digest = restore(name.split("_",1)[1],spec,device)
        return ReferenceChain(pur,base,net).eval(),digest
    if name.startswith(("fusion_","post_")):
        from template_bank import restore, AMPLITUDE
        from advpur.research.diffpure.aspect_discrimination.templates import BoundedFusion, TemplateClassifier
        kind,bank = name.split("_",1)
        if kind=="post" and bank in ("pixels_kpp","texture_balanced"):
            from paths import DOC
            from compare_templates import load_bank
            registered = read(DOC/"appearance_protocol.json")
            net = TemplateClassifier(load_bank(spec,bank)).to(device)
            digest = json_hash([bank,registered["config"],registered["hashes"][bank],"post"])
            return Pipeline(pur,net).eval(),digest
        net,digest = restore(bank,spec,device)
        if kind=="post":
            return Pipeline(pur,net).eval(),json_hash([digest,"post"])
        return BoundedFusion(net,Pipeline(pur,base),AMPLITUDE).eval(),json_hash([digest,"fusion",AMPLITUDE])
    net, adapter, digest = resolve_system(name, spec, base, device)
    return Pipeline(pur, net, zero=name=="zero", adapter=adapter).eval(), digest


def methods(spec):
    if read(OUT/"models"/"complete.json")["protocol"] != json_hash(protocol(spec)):
        raise ValueError("Changed training protocol")
    return ["ddim"] + [f"{kind}_{mode}_{seed}" for seed in SEEDS for kind in MODES for mode in MODES[kind]]
