"""Audit generated-image metrics on validation only. No test images or comparisons are used."""
import sys
import torch

import study as s
import diagnostics as val
import benchmark
import fast_measure
import panels
import replay
import representation as rep
from advpur.research.diffpure.shared_restore import structure


@torch.no_grad()
def verify(device):
    spec = s.setup(device)
    data, _ = val.data.paired(spec, "val")
    ids = data["ids"]
    y = data["y"].to(device)
    clean = data["raw"].to(device)
    support = val.reference_masks.get(spec, "val", ids).to(device)
    readers = {k: panels.network(spec, k, device) for k in rep.NAMES}
    banks = {k: torch.cat([rep.readout(net, x)[1] for x in clean.split(s.BS)]) for k, net in readers.items()}
    calculate = replay.ExactReplay(lambda *args: rep.evaluate(readers, banks, *args), s.BS)
    measure = fast_measure.FixedMeasures(device)
    n = 0
    for j in (0, 10, 410):
        sl = slice(j, j+s.BS)
        x = data["raw_current"][sl].to(device)
        area = support[sl]
        masks = area, structure.masks(clean[sl], area)
        index = torch.arange(j, j+len(x), device=device)
        label, same = rep.matches(y, index)
        parts, references = {}, {}
        for tag, z in (("x", x), ("mean", .5*(x+clean[sl])), ("truth", clean[sl])):
            fidelity = measure(z, clean[sl], x, *masks)
            scores = calculate(z, label, index, same)
            vals = dict(**fidelity, linf=(z-x).abs().flatten(1).amax(1)*255, **scores)
            ref = benchmark.measure(readers, banks, z, y, index, clean[sl], x, masks)
            torch.testing.assert_close(vals, ref, rtol=0, atol=0)
            parts[tag], references[tag] = vals, ref
        packed = torch.stack([fast_measure.pack(stats) for stats in parts.values()]).cpu()
        for (tag, stats), values in zip(parts.items(), packed):
            records = benchmark.to_records("pgd", tag, ids[sl], data["y"][sl], stats, values)
            for i, row in enumerate(records):
                for key, tensor in references[tag].items():
                    target = round(float(tensor[i]), 7) if tensor.is_floating_point() else int(tensor[i])
                    if row[key] != target:
                        raise ValueError(f"Different table value {key}")
                    n += 1
    assert calculate.checks == measure.runner.checks == 2
    print("identical entries", n, "images", 69, "readers", len(readers))
    s.paths.write_once(s.DOC/"performance/measures.json", dict(rows=69, entries=n, exact=True, split="val",
        code=s.signatures(__file__, fast_measure.__file__, benchmark.__file__, rep.__file__, structure.__file__)))


if __name__ == "__main__":
    verify(sys.argv[1])
