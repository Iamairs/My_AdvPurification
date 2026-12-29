"""CPU diagnostic of clean-bright pixels on the ten preselected chips, with rounding intervals."""
from __future__ import annotations

import torch

from .....common.artifacts import atomic_json, file_hash, json_hash
from .. import cross_read as cr, inference, resources, validation
from . import audit, protocol as proto, summary

PERCENTAGES = (1, 5, 10, 100)
ROUNDING = .5001  # Half a gray level, plus margin for FP32 multiplication by 255.


def bright_weights(clean, percent):
    """Distribute the fractional boundary mass equally over ties, independent of position."""
    if not 0 < percent <= 100 or clean.ndim != 4 or clean.shape[1] != 1:
        raise ValueError("Invalid region definition")
    ordered = clean.flatten(1).double()
    k = max(1, round(ordered.shape[1]*percent/100))
    threshold = ordered.topk(k, dim=1, sorted=True).values[:, -1:]
    above, equal = ordered > threshold, ordered == threshold
    weight = above.double()+equal.double()*((k-above.sum(1, keepdim=True)).double()/equal.sum(1, keepdim=True))
    torch.testing.assert_close(weight.sum(1), weight.new_full((len(clean),), k))
    return weight.view(clean.shape)


def rms(error, weights):
    return ((weights*error.square()).flatten(1).sum(1)/weights.flatten(1).sum(1)).sqrt()


def bounds(quantized, clean, weights):
    """Return valid lower and upper bounds on gray-level RMSE before quantization."""
    if (quantized.shape != clean.shape or weights.shape != clean.shape or quantized.dtype != torch.uint8
            or not torch.isfinite(clean).all() or clean.min() < 0 or clean.max() > 1):
        raise ValueError("Expected a rounded image and corresponding unit-scale original")
    low = (quantized.double()-ROUNDING).clamp_min(0)
    high = (quantized.double()+ROUNDING).clamp_max(255)
    target = clean.double()*255
    smallest = (low-target).clamp_min(0)+(target-high).clamp_min(0)
    largest = torch.maximum((low-target).abs(), (high-target).abs())
    return rms(smallest, weights), rms(largest, weights)


def run(cfg):
    prior, groups = audit.read_cache("test", cfg)
    chips, inputs, _ = cr.inputs(cfg, resources.read_json(inference.RECORDS/"sample200.json"))
    sample = validation.example_indices(chips)
    if (json_hash(chips.ids) != prior["protocol"]["ids"]
            or chips.fingerprint["tensors"] != prior["protocol"]["inputs"]
            or any(g["sample"] != sample for g in groups.values())):
        raise ValueError("Wrong linear test sample or tensors")
    for source, x in inputs.items():
        if not torch.equal((x[sample]*255).round().byte(), groups["input"]["images"][source]):
            raise ValueError("Thumbnail and source are not aligned")
    clean = chips.clean[sample]
    rows, individual = [], []
    for percent in PERCENTAGES:
        region = bright_weights(clean, percent)
        for source in cr.GUIDES:
            before = rms((inputs[source][sample].double()-clean.double())*255, region)
            for name in ("local", "joint"):
                output = groups[name]
                low, high = bounds(output["images"][source], clean, region)
                if percent == 100:
                    measured = output["metrics"][source]["rmse"][sample].double()
                    if not ((low <= measured) & (measured <= high)).all():
                        raise ValueError("Full-image RMSE outside rounding interval")
                    torch.testing.assert_close(before, groups["input"]["metrics"][source]["rmse"][sample].double(),
                                               rtol=1.e-6, atol=1.e-5)
                worse, better = low > before, high < before
                raw = groups["input"]["metrics"]
                recovered = summary.masks(output["metrics"][source], raw[source], raw["clean"], source,
                                          chips.labels)["recovered"][sample]
                rows.append(dict(source=source, method=name, top_pct=percent, n=len(sample),
                                 input_rmse=float(before.mean()), min_output=float(low.mean()),
                                 max_output=float(high.mean()), certainly_worse=int(worse.sum()),
                                 certainly_better=int(better.sum()), uncertain=int((~worse & ~better).sum()),
                                 recovered=int(recovered.sum()), recovered_worse=int((recovered & worse).sum())))
                for j, idx in enumerate(sample):
                    individual.append(dict(source=source, method=name, top_pct=percent, index=idx,
                                           input_rmse=float(before[j]), min_output=float(low[j]),
                                           max_output=float(high[j]), certainly_worse=int(worse[j]),
                                           certainly_better=int(better[j]), recovered=int(recovered[j])))
    tables = {}
    for name, data in (("bright", rows), ("bright_examples", individual)):
        path = proto.RESULTS/(name+".csv")
        proto.save_csv(path, data)
        tables[path.name] = file_hash(path)
    atomic_json(proto.RESULTS/"bright.json", dict(scope="post_hoc_preselected_ten_only", samples=sample,
                clean_percent=PERCENTAGES, rounding_margin=ROUNDING, parent=prior["tables"],
                code=file_hash(__file__), tables=tables))
    print("verified", len(individual), "bright-region comparisons from", len(sample), "different clean chips")
