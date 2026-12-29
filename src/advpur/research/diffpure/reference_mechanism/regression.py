"""Nonparametric controls. No labels or angles are used as model inputs."""
import torch
from torch.nn import functional as F

from ..trajectory_reference import blocks


def select(stats, layers="123"):
    parts = blocks(stats)
    return [parts[int(i)-1][:, None] for i in layers]


def flat(stats, layers="123"):
    return torch.cat(select(stats, layers), dim=-1).squeeze(1)


def ridge(x, y, xq, penalty=.1):
    """Primal ridge with an intercept and the same normalized descriptor as KRR."""
    mu, bias = x.mean(0), y.mean(0)
    z = (x-mu).double()
    gram = z.T @ z
    gram.diagonal().add_(penalty)
    w = torch.cholesky_solve(z.T @ (y-bias).double(), torch.linalg.cholesky(gram))
    return (xq-mu) @ w.to(y) + bias


def deletion_terms(model):
    """Inverse and dual coefficients for an exact, fixed-preprocessing kernel deletion."""
    x = model.anchors.double()
    gram = model.kernel(x, x)
    gram.diagonal().add_(.1)
    return torch.cholesky_inverse(torch.linalg.cholesky(gram))


def delete(model, inverse, xq, removed, batch=128):
    """Delete a different subset of training examples per query using a Schur complement.

    The encoder, kernel scale and fixed offset remain as fitted on the clean training set.
    No contribution from the omitted examples remains in the conditional kernel solve.
    """
    if removed.ndim != 2 or removed.size(0) != len(xq) or removed.size(1) >= len(model.anchors):
        raise ValueError("Invalid deletion set")
    k = model.kernel(xq.double(), model.anchors.double())
    c = model.coeff.double()
    full = model.center.double() + k @ c
    h = k @ inverse
    out = []
    for j in range(0, len(k), batch):
        sl = slice(j, j+batch)
        idx = removed[sl]
        sub = inverse[idx[:, :, None], idx[:, None, :]]
        weights = torch.linalg.solve(sub, h[sl].gather(1, idx).unsqueeze(2))
        out.append(full[sl] - (weights.transpose(1, 2) @ c[idx]).squeeze(1))
    return torch.cat(out).to(xq)
