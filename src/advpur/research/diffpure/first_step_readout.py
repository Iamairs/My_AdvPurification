"""Post-hoc diagnostics. Clean reference chips and labels are never inputs to a defense."""
import torch
from torch.nn import functional as F


def margin(logits, labels):
    """Positive exactly for a unique correct argmax."""
    if logits.ndim != 2 or labels.shape != (len(logits),) or logits.size(1) < 2:
        raise ValueError("Expected one target per score vector")
    truth = logits.gather(1, labels[:, None]).flatten()
    others = logits.masked_fill(F.one_hot(labels, logits.size(1)).bool(), -torch.inf)
    return truth - others.amax(1)


def decision_basis(weight):
    """Orthonormal basis for all pairwise linear score differences (float64)."""
    matrix = weight.double()
    differences = matrix - matrix.mean(0)
    _, values, vh = torch.linalg.svd(differences, full_matrices=False)
    threshold = torch.finfo(values.dtype).eps * max(matrix.shape) * values.max()
    return vh[values > threshold].T.contiguous()


def project(vectors, basis):
    return vectors.double() @ basis @ basis.T


def centered_fraction(vectors, labels):
    """Fraction of total variation accounted for by empirical class means."""
    z = vectors.double()-vectors.double().mean(0)
    groups = [z[labels == k] for k in labels.unique()]
    return float(sum(len(g)*g.mean(0).square().sum() for g in groups)/z.square().sum().clamp_min(1e-14))


def drift(vectors, clean):
    """Squared same-field change divided by the summed clean sample variance (population)."""
    if clean.shape != vectors.shape or clean.ndim != 2:
        raise ValueError("Unpaired vectors")
    c = clean.double()
    scale = (c-c.mean(0)).square().sum()
    if scale <= 0:
        raise ValueError("Empty signal variation")
    return float((vectors.double()-c).square().sum()/scale)


def retrieval(vectors, teachers, labels):
    """Cosine top-one and midrank within each query's class, with fractional credit for exact ties."""
    if vectors.shape != teachers.shape or vectors.ndim != 2 or labels.shape != (len(vectors),):
        raise ValueError("Mismatched queries or labels")
    q = F.normalize(vectors.double(), dim=1)
    g = F.normalize(teachers.double(), dim=1)
    scores = q @ g.T
    valid = labels[:, None] == labels[None, :]
    if (valid.sum(1) < 2).any():
        raise ValueError("Need at least two images per class")
    mine = scores.diagonal()[:, None]
    above = ((scores > mine) & valid).sum(1)
    equal = ((scores == mine) & valid).sum(1)
    match = (above == 0).double()/equal
    rank = 1.+above.double()+(equal-1)*.5
    same = ((scores*valid).sum(1)-mine.flatten())/(valid.sum(1)-1)
    return dict(top1=match, rank=rank, cosine=mine.flatten(), gap=mine.flatten()-same)


def clean_fraction(vectors, teachers, labels):
    """Within-class prediction R² after removing method-specific class offsets, only for diagnostics."""
    if vectors.shape != teachers.shape or labels.shape != (len(vectors),):
        raise ValueError("Unpaired observations")
    centered = []
    for z in (vectors, teachers):
        result = torch.empty_like(z, dtype=torch.float64)
        for label in labels.unique():
            block = z[labels == label].double()
            result[labels == label] = block-block.mean(0)
        centered.append(result)
    pred, target = centered
    return float(1-(pred-target).square().sum()/target.square().sum().clamp_min(1e-14))


def portions(actual, target, basis):
    """Error in the score-contrast subspace vs its orthogonal complement."""
    diff = actual.double()-target.double()
    component = project(diff, basis)
    other = diff-component
    total, parallel, perpendicular = [t.square().sum(1) for t in (diff, component, other)]
    torch.testing.assert_close(parallel+perpendicular, total, atol=1e-10, rtol=1e-9)
    return total, parallel, perpendicular


def pixel_rms(x):
    return 255*x.double().flatten(1).square().mean(1).sqrt()


def response_change(x, clean):
    """Project the paired effect on the input difference, without interpreting it as energy."""
    v = x.double().flatten(1)
    u = clean.double().flatten(1)
    return (u*v).sum(1) / u.square().sum(1).clamp_min(1e-14)
