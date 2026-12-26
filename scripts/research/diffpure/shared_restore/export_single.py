"""Write a local one-file SAR inference bundle and compare it with its pinned training lineage."""
import argparse
import copy
import os

import torch

import study as s
import freeze
import generate_joint
import local_observations
import publish_fidelity
from advpur.research.diffpure.shared_restore import single


@torch.no_grad()
def export(plan):
    spec = s.setup("cpu")
    if plan != freeze.primary(plan["source"]):
        raise ValueError("The chosen model has changed")
    entry = next(v for v in plan["models"] if plan["primary"] in v["methods"])
    option = entry["methods"][plan["primary"]]
    if option["source"] not in ("pair", "self"):
        raise ValueError("The selected model does not use a semantic feedback condition")
    net, record = publish_fidelity.load(spec, entry, "cpu")
    head = copy.deepcopy(s.paths.classifier(spec, "cpu").backbone.fc)
    model = single.SingleRestore(net, head, spec["classifier"]["classes"], option.get("adjust"),
                                 source=option["source"]).eval()
    root = s.ROOT/"standalone"/plan["tag"]
    root.mkdir(exist_ok=True, parents=True)
    file = root/"mstar_single.pt"
    provenance = dict(plan=s.json_hash(plan), checkpoint=record["parameters"], run=entry["run"],
                      classifier=spec["classifier"]["sha256"], dataset=spec["splits"], source=option["source"],
                      readout=s.ct.fingerprint(head.parameters()))
    data = dict(format=single.FORMAT, domain="mstar_soc_sqrt_v3", model=s.read(s.PRIOR/"capacity.json")["model"],
                source=option["source"], range=[0, 1], times=[net.low, net.actual, net.high],
                adjustment=model.adjustment, classes=list(model.classes), provenance=provenance, state=model.state_dict())
    if not file.exists():
        temp = root/("mstar_single_"+str(os.getpid())+".tmp")
        torch.save(data, temp)
        temp.replace(file)
    checksum = s.sha(file)
    loaded, primary = single.restore_model(file, sha256=checksum)
    if primary != option["source"] or torch.load(file, map_location="cpu", weights_only=True)["provenance"] != provenance:
        raise ValueError("Different export provenance")
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), atol=0, rtol=0)
    meta = local_observations.metadata("val")
    samples = local_observations.batch(meta, 0)
    x = samples["samples"]["pgd"]["x"][:2]
    eps = torch.randn(x.shape, generator=torch.Generator().manual_seed(26885))
    torch.testing.assert_close(loaded(x, eps), generate_joint.deployed(net, option)(x, eps), rtol=0, atol=0)
    checks = []
    for key in dict.fromkeys((plan["primary"], plan["early"], plan["low"], "swap_single")):
        cfg = entry["methods"][key]
        result = loaded.predict(x, eps, source=cfg["source"])
        expected = generate_joint.deployed(net, cfg)(x, eps)
        torch.testing.assert_close(expected, result.image, rtol=0, atol=0)
        if cfg["source"] == "self":
            target = net.estimate(x, source="self")[1]
        elif cfg["source"] == "single":
            target = net.observe(x, eps)
        else:
            target = .5*(net.observe(x, eps)+net.observe(x, -eps))
        torch.testing.assert_close(target, result.descriptor, rtol=0, atol=0)
        torch.testing.assert_close(head(target), result.logits, rtol=0, atol=0)
        checks.append(dict(method=key, source=cfg["source"], images=len(x), exact=True))
    info = dict(**provenance, file=file.relative_to(s.paths.ROOT).as_posix(), sha256=checksum, bytes=file.stat().st_size,
                total=sum(p.numel() for p in loaded.parameters()), readout_count=sum(p.numel() for p in head.parameters()),
                image_count=sum(p.numel() for p in net.parameters()), scope="cpu_export_validation_only",
                ids=samples["ids"][:len(x)], checks=checks, code=s.signatures(__file__, single.__file__))
    s.paths.write_once(s.DOC/"standalone"/(plan["tag"]+".json"), info)
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan")
    args = p.parse_args()
    export(s.read(s.paths.ROOT/args.plan))
