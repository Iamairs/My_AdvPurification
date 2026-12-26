"""Permutations are analysis tools only. The deployed predictor never receives other images or labels."""
import torch


def permutation(labels, kind, seed=260917):
    """Fixed bijections for within-class and between-class reference substitutions."""
    if labels.ndim != 1 or len(labels) < 2:
        raise ValueError("Need a vector of class indices")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    y = labels.cpu()
    indices = torch.arange(len(y))
    groups = []
    for k in torch.unique(y):
        subset = indices[y == k]
        groups.append(subset[torch.randperm(len(subset), generator=generator)])
    key = torch.empty_like(indices)
    if kind == "within":
        if min(map(len, groups)) < 2:
            raise ValueError("A class has no alternative instance")
        for subset in groups:
            key[subset] = subset.roll(1)
    elif kind == "between":
        n = max(map(len, groups))
        if n*2 > len(y):
            raise ValueError("A majority class makes a negative derangement impossible")
        ordering = torch.randperm(len(groups), generator=generator)
        ring = torch.cat([groups[i] for i in ordering.tolist()])
        key[ring] = ring.roll(n)
    elif kind == "random":
        order = indices[torch.randperm(len(y), generator=generator)]
        key[order] = order.roll(1)
    else:
        raise ValueError(kind)
    if (kind == "within" and not torch.equal(y, y[key])) or (kind == "between" and (y == y[key]).any()):
        raise ValueError("Incorrect semantic replacement")
    if not torch.equal(key.sort().values, indices) or (key == indices).any():
        raise ValueError("Substitution must be bijective without fixed points")
    return key.to(labels.device)


def matched_class_mean(features, labels):
    """Leave the query out. Used only to quantify how much instance variation matters."""
    if len(features) != len(labels) or features.ndim != 2:
        raise ValueError("Expected aligned features")
    result = torch.empty_like(features)
    for k in torch.unique(labels):
        mask = labels == k
        values = features[mask]
        if len(values) < 2:
            raise ValueError("Singleton class")
        result[mask] = (values.sum(0, keepdim=True)-values)/(len(values)-1)
    return result
