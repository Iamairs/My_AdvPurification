"""Per-image outcomes used for paired analyses. Ground truth enters only here."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ..diffpure.reference_mechanism.image_measures import measures
from .reference import read


@torch.no_grad()
def evaluate_images(image, clean, observed, base, y, readers, aux, batch=20):
    if (image.shape != clean.shape or len(y) != len(image) or not image.isfinite().all()
            or image.min() < 0 or image.max() > 1):
        raise ValueError("Invalid purified amplitude image")
    columns = {}
    def add(key, t):
        columns.setdefault(key, []).append(t.detach().cpu())
    for i in range(0, len(y), batch):
        sel = slice(i, i+batch)
        z, c, x, b, target = (a[sel] for a in (image, clean, observed, base, y))
        for key, value in measures(z, c).items():
            add("rmse255" if key == "rmse" else key, value)
        for label, other in (("base", b), ("input", x)):
            add("delta_"+label+"255", (z-other).flatten(1).square().mean(1).sqrt()*255)
        for name, reader in dict(**readers, auxiliary=aux).items():
            scores = reader(z)
            add(name, scores.argmax(1))
            if name == "resnet18":
                right = scores.gather(1, target[:, None]).squeeze(1)
                other = scores.masked_fill(F.one_hot(target, scores.shape[1]).bool(), -torch.inf).amax(1)
                add("class_margin", right-other)
        add("semantic_cos", F.cosine_similarity(read(aux, z)[1], read(aux, c)[1]))
    return {k: torch.cat(parts).tolist() for k, parts in columns.items()}
