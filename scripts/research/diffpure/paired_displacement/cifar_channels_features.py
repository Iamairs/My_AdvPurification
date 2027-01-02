"""Observe the frozen evaluation reader's existing forward pass, without changing its output."""

import torch
from torch.nn.functional import cosine_similarity


def norms(v):
    return torch.linalg.vector_norm(v.flatten(1), dim=1)


def distance(v, target):
    """Distinguish spatial response disagreement from per-channel contrast disagreement."""
    if v.shape != target.shape or v.ndim != 4:
        raise ValueError("Mismatched reader responses")
    scale = target.std((2, 3), correction=0)
    current = v.std((2, 3), correction=0)
    return dict(
        relative=norms(v - target) / norms(target).clamp_min(1.0e-8),
        spread=norms(current - scale) / norms(scale).clamp_min(1.0e-8),
        pooled=cosine_similarity(v.mean((2, 3)), target.mean((2, 3)), dim=1),
    )


class Capture:
    def __init__(self, net):
        if net.training:
            raise ValueError("Expected a frozen classifier in evaluation mode")
        self.modules = {
            "conv": net.backbone.conv1,
            "early": net.backbone.layer1,
            "late": net.backbone.layer4,
        }
        self.reference = {}

    def observe(self, score, *, baseline=False):
        features = {k: [] for k in self.modules}
        handles = []
        try:
            for name, module in self.modules.items():

                def keep(_module, _args, value, k=name):
                    features[k].append(value.detach().clone())

                handles.append(module.register_forward_hook(keep))
            row = score()
        finally:
            for handle in handles:
                handle.remove()
        signals = {}
        for name, parts in features.items():
            value = torch.cat(parts)
            if len(value) != len(row["pred"]):
                raise ValueError("Classifier result and response batch do not match")
            if baseline:
                self.reference[name] = value
            for metric, arr in distance(value, self.reference[name]).items():
                signals[name + "_" + metric] = arr.tolist()
        return row, signals
