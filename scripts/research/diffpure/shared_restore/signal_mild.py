"""Complete the registered native/mild/medium validation grid for the six earlier models."""
import gc
import sys
import time

import torch

import study as s
import assess_fidelity as evaluation
import assess_signal
import diagnostics as val
import generate_joint
import train_signal

DEST = s.DOC/"signal_mild"


@torch.no_grad()
def complete(spec, device, model, base, snapshot, batches, scorer):
    original = assess_signal.DEST/base/"3000"
    metadata = s.read(original/"protocol.json")
    if (metadata["model"] != snapshot or metadata["inputs"] != s.json_hash(val.metadata())
            or s.read(original/"complete.json")["protocol"] != s.json_hash(metadata)):
        raise ValueError("Incompatible archive")
    native = metadata["method"]
    methods = {native: dict(source=native), native+"_mild": dict(source=native, adjust=evaluation.MILD)}
    cfg = dict(original=s.json_hash(metadata), method=native, model=snapshot, options=methods,
               code=s.signatures(__file__, evaluation.__file__, generate_joint.__file__, train_signal.__file__))
    dest = DEST/base
    s.paths.write_once(dest/"protocol.json", cfg)
    standard = [r for r in s.read_csv(original/"items.csv") if r["method"] == native]
    generator = generate_joint.Generator(model, methods, device)
    rows = []
    for j, rt, x, field, y, ids, clean, masks in batches:
        images, _ = generator(x, field)
        if j == 0:
            for k, options in methods.items():
                reference = generate_joint.deployed(model, options)(x, field)
                torch.testing.assert_close(images[k], reference, rtol=0, atol=0)
        rows.extend(scorer(rt, images, x, y, ids, clean, masks))
    actual = [{k: str(v) for k, v in r.items()} for r in rows if r["method"] == native]
    if actual != standard or len(actual) != 3*413:
        raise ValueError("Replayed development measurements differ")
    val.summary([r for r in rows if r["method"] == native+"_mild"], dest)
    s.paths.write_once(dest/"complete.json", dict(protocol=s.json_hash(cfg), replayed=len(actual),
        items=s.sha(dest/"items.csv"), original=s.sha(original/"items.csv")))


@torch.no_grad()
def run(device):
    spec = s.setup(device)
    teacher = s.paths.classifier(spec, device)
    old, _ = val.previous(spec, device)
    scorer = evaluation.Scorer(dict(res=teacher, other=old), device)
    data, _ = val.data.paired(spec, "val")
    field = val.data.noise(data, "val", device)
    if s.ct.fingerprint([field]) != val.data.metadata("val")["field"]:
        raise ValueError("Unexpected validation field")
    batches = [(j, rt, d["x"], field[j:j+s.BS].to(device), y, ids, clean, masks)
               for j, rt, d, ids, y, clean, masks in val.groups(val.metadata(), spec, device)]
    start = time.monotonic()
    for mode in train_signal.RECIPES:
        base = train_signal.name(mode)
        net, record = train_signal.load_net(spec, base, device)
        complete(spec, device, net, base, record, batches, scorer)
        del net
        gc.collect()
        torch.cuda.empty_cache()
        print(base, round(time.monotonic()-start, 2), s.gpu_memory(device), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
