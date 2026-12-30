"""Post-hoc, single-stage activation substitutions in a frozen classifier."""
from __future__ import annotations

import torch

from . import capture as c

SHUFFLE_SEED = 739002
SINGLE = (*c.SINGLE, "ddim01")
SETTINGS = ("unchanged", "mean_shift", "matched_map", "fixed_mean", "shuffle",
            "fixed_shuffle", "mean_only", "fixed_relu", "fixed_relu_shuffle")


def spatial_mean(h):
    return h.mean((2, 3), keepdim=True)


def shuffle(h, order):
    if order.ndim != 2 or order.shape != (len(h), h.size(-1)*h.size(-2)):
        raise ValueError("Use one spatial permutation per image")
    return h.flatten(2).gather(2, order[:, None].expand(-1, h.size(1), -1)).view_as(h)


def permutations(n, size, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(size, generator=generator) for _ in range(n)])


def treatments(value, clean_mean, processed_mean, order):
    """Input means come only from the 500 paired training references. No truth or test labels."""
    if clean_mean.shape != processed_mean.shape or clean_mean.shape != (1, *value.shape[1:]):
        raise ValueError("Unpaired training centers")
    mu = spatial_mean(value)
    fixed = value-mu+spatial_mean(clean_mean)
    return dict(unchanged=value, mean_shift=value+spatial_mean(clean_mean-processed_mean),
                matched_map=value+clean_mean-processed_mean, fixed_mean=fixed,
                shuffle=shuffle(value, order), fixed_shuffle=shuffle(fixed, order),
                mean_only=mu.expand_as(value), fixed_relu=fixed.relu(),
                fixed_relu_shuffle=shuffle(fixed.relu(), order))


def tail(net, layer, features):
    if layer not in (1, 2, 3, 4):
        raise ValueError("Expected layer 1 to 4")
    backbone = net.backbone
    h = features
    for k in range(layer+1, 5):
        h = getattr(backbone, f"layer{k}")(h)
    return backbone.fc(backbone.avgpool(h).flatten(1))


def classify(net, values, raw_centers, proc_centers, device):
    result = {}
    for layer in range(1, 5):
        n = len(values[layer])
        order = permutations(n, values[layer][0, 0].numel(), SHUFFLE_SEED+layer)
        preds = {k: [] for k in SETTINGS}
        for i in range(0, n, c.BATCH):
            selection = slice(i, i+c.BATCH)
            feat = values[layer][selection].to(device)
            substitutions = treatments(feat, raw_centers[layer].to(device), proc_centers[layer].to(device),
                                       order[selection].to(device))
            for k, h in substitutions.items():
                logits = tail(net, layer, h.contiguous())
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite classification")
                preds[k].append(logits.argmax(1).cpu())
        result[layer] = {k: torch.cat(v) for k, v in preds.items()}
        if not torch.equal(result[layer]["unchanged"], values[0]):
            raise ValueError("Re-running the unchanged tail must reproduce the frozen classifier")
        if layer == 4:
            for a, b in (("unchanged", "shuffle"), ("fixed_mean", "fixed_shuffle"),
                         ("fixed_relu", "fixed_relu_shuffle"), ("unchanged", "mean_only")):
                if not torch.equal(result[layer][a], result[layer][b]):
                    raise ValueError("Spatial permutation at Layer4 changed a globally pooled decision")
    return result


def centers(features):
    return {i: features[i].double().mean(0, keepdim=True).float() for i in range(1, 5)}
