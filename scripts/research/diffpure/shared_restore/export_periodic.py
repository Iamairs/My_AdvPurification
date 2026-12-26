"""Verify the low-time periodic export on clean and corrupted development samples before publication."""
import copy
import os

import torch

import study as s
import translation_eval as tr
from advpur.research.diffpure.shared_restore import periodic_single as deploy, single


@torch.no_grad()
def export():
    spec = s.setup("cpu")
    torch.set_num_threads(2)
    plan = s.read(tr.REGISTERED)
    if plan != tr.plan():
        raise ValueError("Changed experimental controls")
    entry = next(v for v in plan["models"] if v["group"] == "shift_equivariant")
    name = entry["group"]
    net, identity = tr.network(spec, entry["mode"], "cpu")
    head = copy.deepcopy(s.paths.classifier(spec, "cpu").backbone.fc)
    model = deploy.PeriodicRestore(net, head, spec["classifier"]["classes"]).eval().requires_grad_(False)
    layers = list(model.periodic_layers)
    if (entry["parameters"] != identity["parameters"] or s.json_hash(layers) != identity["layers"]
            or entry["methods"][name] != dict(source="self", periodic=True)):
        raise ValueError("Unmatched original configuration")
    provenance = dict(plan=s.json_hash(plan), checkpoint=identity["parameters"], run=entry["run"],
                      classifier=spec["classifier"]["sha256"], dataset=spec["splits"],
                      readout=s.ct.fingerprint(head.parameters()))
    data = dict(format=deploy.FORMAT, domain="mstar_soc_sqrt_v3", model=s.read(s.PRIOR/"capacity.json")["model"],
                source="self", low=net.low, radius=net.radius, range=[0, 1], padding="circular", layers=layers,
                classes=list(model.classes), provenance=provenance, state=model.state_dict())
    root = s.ROOT/"standalone"/name
    root.mkdir(exist_ok=True, parents=True)
    file = root/"mstar_single.pt"
    if not file.exists():
        temp = root/("periodic_"+str(os.getpid())+".tmp")
        torch.save(data, temp)
        temp.replace(file)
    checksum = s.sha(file)
    loaded, source = deploy.restore_periodic(file, sha256=checksum)
    if (source != "self" or loaded.classes != model.classes
            or torch.load(file, map_location="cpu", weights_only=True)["provenance"] != provenance):
        raise ValueError("Different deployment configuration")
    torch.testing.assert_close(loaded.state_dict(), model.state_dict(), rtol=0, atol=0)
    checks = []
    for j, rt, observed, ids, y, clean, masks in tr.val.groups(tr.val.metadata(), spec, "cpu"):
        if j:
            break
        for offset in tr.OFFSETS["test"]:
            x = observed["x"][:2].roll(offset, (-2, -1))
            result = loaded.predict(x)
            expected, desc = net.estimate(x, source="self")
            torch.testing.assert_close(result.image, expected, rtol=0, atol=0)
            torch.testing.assert_close(result.descriptor, desc, rtol=0, atol=0)
            torch.testing.assert_close(result.logits, head(desc), rtol=0, atol=0)
            checks.append(dict(route=rt, shift=list(offset), exact=True, ids=ids[:2]))
    if len(checks) != 12:
        raise ValueError("Incomplete export check")
    with torch.enable_grad():
        x = clean[:1].detach().requires_grad_()
        output = loaded.predict(x)
        gradients = [torch.autograd.grad(z.square().mean(), x, retain_graph=True)[0]
                     for z in (output.image, output.logits)]
        if any(not q.isfinite().all() or q.abs().sum() == 0 for q in gradients):
            raise ValueError("Missing or non-finite input gradient")
    info = dict(**provenance, file=file.relative_to(s.paths.ROOT).as_posix(), sha256=checksum,
                format=deploy.FORMAT, source=source, layers=len(layers), bytes=file.stat().st_size,
                total=sum(p.numel() for p in loaded.parameters()), readout_count=sum(p.numel() for p in head.parameters()),
                image_count=sum(p.numel() for p in net.parameters()), scope="cpu_export_validation_only",
                gradients="image and semantics finite and nonzero", checks=checks,
                code=s.signatures(__file__, deploy.__file__, single.__file__, tr.tr.__file__, tr.__file__))
    s.paths.write_once(s.DOC/"standalone"/(name+".json"), info)
    print(file, checksum, len(checks)*2, info["gradients"])


if __name__ == "__main__":
    export()
