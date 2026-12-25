"""Separate decision information from feature directions invisible to a linear head."""
import torch
from torch.nn import functional as F


def decision_basis(weight):
    """Orthonormal rows spanning all pairwise differences of classifier weights."""
    if weight.ndim != 2 or len(weight) < 2:
        raise ValueError("Expected at least two classification weights")
    w = weight.double()
    differences = w[1:]-w[:1]
    _, s, vh = torch.linalg.svd(differences, full_matrices=False)
    threshold = torch.finfo(w.dtype).eps*max(differences.shape)*s[0]
    return vh[s > threshold].to(weight)


def projected(h, basis):
    return (h @ basis.T) @ basis


def replace_residual(h, basis, mean):
    """Keep class score differences and total norm. Only replace the residual direction."""
    p = projected(h, basis)
    rest = mean-projected(mean, basis)
    if (rest.norm(dim=-1) < 1e-8).any():
        raise ValueError("Cannot infer a common direction from a zero residual")
    return p + (h-p).norm(dim=-1, keepdim=True)*F.normalize(rest, dim=-1)


def centered(scores):
    return scores-scores.mean(-1, keepdim=True)


def within_class_match(h, clean, labels):
    """Paired vs all other same-class cosine. Labels are for evaluation only."""
    if h.ndim != 2 or h.shape != clean.shape or len(h) != len(labels):
        raise ValueError("Unpaired query")
    q, y = F.normalize(h, dim=-1), F.normalize(clean, dim=-1)
    own = (q*y).sum(-1)
    others = torch.empty_like(own)
    for cls in labels.unique():
        selected = labels == cls
        n = int(selected.sum())
        if n < 2:
            raise ValueError("Within-class comparisons need at least two samples")
        others[selected] = (q[selected]*(y[selected].sum(0)-y[selected])).sum(-1)/(n-1)
    return own, others
