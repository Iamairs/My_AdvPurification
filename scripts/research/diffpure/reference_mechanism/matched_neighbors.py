"""Audit only: delete randomly selected training descriptors with matched class counts."""
import torch

from common import (DOC, begin, cached, metric, paths, reg, ro, write_rows)


@torch.no_grad()
def main():
    spec = begin()
    fc = paths.classifier(spec, "cpu").backbone.fc
    stats, target, y, _, _ = cached(spec)
    model = ro.SemanticReference(reg.select(stats["train"]["clean"]), target)
    inverse = reg.deletion_terms(model)
    rows = []
    for split in ("val", "test"):
        for route, v in stats[split].items():
            enc = model.encode(reg.select(v))
            sim = enc @ model.anchors.T
            near = sim.argsort(descending=True, stable=True)[:, :50]
            refit = reg.delete(model, inverse, enc, near)
            wrong = fc(refit).argmax(1) != y[split]
            for seed in (316, 317, 318):
                rng = torch.Generator().manual_seed(seed)
                lookup = torch.arange(len(target))
                for label in y["train"].unique():
                    group = torch.where(y["train"] == label)[0]
                    lookup[group] = group[torch.randperm(len(group), generator=rng)]
                matched = lookup[near]
                if not torch.equal(y["train"][near], y["train"][matched]):
                    raise ValueError("Class histogram mismatch")
                reduced = reg.delete(model, inverse, enc, matched)
                ok = fc(reduced).argmax(1) == y[split]
                overlap = (matched[:, :, None] == near[:, None, :]).any(2).float().sum(1)
                rows.append(dict(split=split, route=route, seed=seed, **metric(fc, reduced, y[split]),
                                 nearest_correct=int((~wrong).sum()), rescued=int((wrong & ok).sum()),
                                 lost=int((~wrong & ~ok).sum()), overlap=float(overlap.mean())))
    write_rows(DOC/"matched_neighbors.csv", rows)
    print("Matched query-specific deletion sets", flush=True)


if __name__ == "__main__":
    main()
