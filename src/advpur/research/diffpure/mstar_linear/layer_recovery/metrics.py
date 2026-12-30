"""Paired feature diagnostics. Only clean training references define origins and nearest neighbors."""
from __future__ import annotations

import torch
from torch.nn import functional as F

VIEWS = ("map", "gap", "spatial")
KEYS = ("x", "a", "x2", "a2", "other")


def row_unit(x):
    norm = x.norm(dim=1, keepdim=True)
    if (norm <= 1.e-12).any() or not torch.isfinite(norm).all():
        raise ValueError("Zero or invalid feature vector")
    return x/norm


def describe(features, layer, view, device):
    if view not in VIEWS:
        raise ValueError("Unknown pooling mode")
    def vector(entry):
        if view == "gap":
            return entry[-layer].to(device=device, dtype=torch.double)
        v = entry[layer].to(device=device, dtype=torch.double)
        if view == "spatial":
            v = v - v.mean((2, 3), keepdim=True)
        return v.flatten(1)
    return {k: vector(v) for k, v in features.items()}


def reference(train):
    center = train.mean(0)
    spread = train.std(0, unbiased=False)
    radius = spread.norm()
    if radius <= 1.e-12:
        raise ValueError("Collapsed reference")
    return center, radius, row_unit(train-center)


def similarity(a, b):
    if a.shape != b.shape:
        raise ValueError("ID or spatial dimension mismatch")
    return (row_unit(a)*row_unit(b)).sum(1)


def compare_bank(base, query, y):
    """Rows are queries, columns are gallery. Compare all other IDs of the same class."""
    if (base.shape != query.shape or len(y) != len(query) or
            y.unique().numel() < 2 or y.unique(return_counts=True)[1].min() < 2):
        raise ValueError("Need at least two classes and two paired examples in each")
    score = row_unit(query) @ row_unit(base).T
    cls = y[:, None] == y[None, :]
    peers = cls & ~torch.eye(len(y), device=cls.device, dtype=torch.bool)
    def masked(mask):
        return (score*mask).sum(1)/mask.sum(1)
    diag = score.diagonal()
    # A tie does not identify the original.
    nearest = diag > score.masked_fill(~peers, -torch.inf).max(1).values
    return dict(pair=diag, same=masked(peers), different=masked(~cls), top=nearest)


def neighbor(bank, train_y, query):
    return train_y[(row_unit(query) @ bank.T).argmax(1)]


def distribution(value, center, radius):
    spread, mu = torch.std_mean(value, dim=0, unbiased=False)
    return dict(activation_mean=float(mu.mean()), activation_std=float(value.std(unbiased=False)),
                mean_shift=float((mu-center).norm()/radius), spread=float(spread.norm()/radius))


def four_way(raw, transformed, y, train_y):
    """Use the original clean training mean for recovery and the transformed one for stability."""
    mu, radius, bank = reference(raw["train"])
    md, rd, dbank = reference(transformed["train"])
    x, a = raw["x"]-mu, raw["a"]-mu
    u, v, p, q, donor = [transformed[k]-md for k in KEYS]
    dx, da = transformed["x"]-mu, transformed["a"]-mu
    scale = md-mu
    clean_change = dx-x
    residual = v-u
    err = da-x
    torch.testing.assert_close(clean_change+residual, err, atol=1.e-10, rtol=1.e-10)
    raw_gallery = compare_bank(x, da, y)
    aligned = compare_bank(x, v, y)
    norm = lambda h: h.norm(dim=1)/radius
    before = similarity(x, a)
    after = raw_gallery["pair"]
    stats = dict(x_a=before, dx_da=similarity(u, v), x_dx=similarity(x, dx), x_da=after,
                 delta=after-before, x_dx_centered=similarity(x, u), x_da_centered=aligned["pair"],
                 x_da2=similarity(x, q+scale), delta2=similarity(x, q+scale)-before,
                 x_da2_centered=similarity(x, q), dx_da2=similarity(u, q), dx_dx2=similarity(u, p),
                 dx2_da2=similarity(p, q), other_da=similarity(donor, v),
                 same_raw=raw_gallery["same"], diff_raw=raw_gallery["different"],
                 same_centered=aligned["same"], diff_centered=aligned["different"],
                 own_raw=raw_gallery["top"], own_centered=aligned["top"],
                 dist_x_a=norm(a-x), dist_x_dx=norm(clean_change), dist_x_da=norm(err),
                 dist_x_da2=norm(q+scale-x), dist_dx_da=norm(residual), dist_dx_da2=norm(q-u),
                 dist_x_da_centered=norm(v-x), dist_dx_da_own=(v-u).norm(dim=1)/rd,
                 interaction=2*(clean_change*residual).sum(1)/radius.square(),
                 closer=norm(err) < norm(a-x), both=(after > before) & (norm(err) < norm(a-x)),
                 knn_x=neighbor(bank, train_y, x), knn_a=neighbor(bank, train_y, a),
                 knn_dx=neighbor(bank, train_y, dx), knn_da=neighbor(bank, train_y, da),
                 knn_da_centered=neighbor(bank, train_y, v), knn_dx_own=neighbor(dbank, train_y, u),
                 knn_da_own=neighbor(dbank, train_y, v), knn_da2_own=neighbor(dbank, train_y, q))
    stats["near_gain"] = stats["dist_x_a"]-stats["dist_x_da"]
    stats["near_gain2"] = stats["dist_x_a"]-stats["dist_x_da2"]
    stats["match_gain"] = after-stats["same_raw"]
    stats["match_gain_centered"] = aligned["pair"]-stats["same_centered"]
    stats["same_noise_gain"] = stats["dx_da"]-stats["other_da"]
    torch.testing.assert_close(stats["dist_x_da"].square(), stats["dist_x_dx"].square()
                               + stats["dist_dx_da"].square()+stats["interaction"])
    shifts = {k: distribution(v, mu, radius) for k, v in
              (("x", raw["x"]), ("a", raw["a"]), ("dx", transformed["x"]), ("da", transformed["a"]))}
    return stats, shifts


def energy_mask(x, side):
    """Top tenth of blocks by original image energy. No fixed target coordinates."""
    if x.ndim != 4 or x.shape[1] != 1 or x.size(-1) % side or x.size(-1) != x.size(-2):
        raise ValueError("Expected square grayscale images and a matching grid")
    block = x.size(-1)//side
    energy = F.avg_pool2d(x.double().square(), block).flatten(1)
    k = max(1, round(.1*side*side))
    cutoff = energy.topk(k).values[:, -1:]
    return energy >= cutoff


def localized(raw, processed, image, layer):
    """Spatial-only feature vectors after per-image channel demeaning. Use the same sites throughout."""
    mask = energy_mask(image, raw["x"][layer].size(-1))
    def center(v):
        v = v.flatten(2).double()
        return v-v.mean(2, keepdim=True)
    x, a, u, v, w = map(center, [raw["x"][layer], raw["a"][layer], processed["x"][layer],
                                 processed["a"][layer], processed["a2"][layer]])
    def cosine(h, k, region):
        prod = ((h*k).sum(1)*region).sum(1)
        den = ((h.square().sum(1)*region).sum(1)*(k.square().sum(1)*region).sum(1)).sqrt()
        if (den <= 0).any():
            raise ValueError("Empty regional activation")
        return prod/den
    def hot(h):
        en = h.square().sum(1)
        return en >= en.topk(max(1, round(.1*en.size(1)))).values[:, -1:]
    def iou(h, k):
        return (hot(h) & hot(k)).sum(1).double()/(hot(h) | hot(k)).sum(1)
    result = dict(hot_raw=iou(x, a), hot_dx=iou(x, u), hot_da=iou(x, v), hot_da2=iou(x, w),
                  hot_pair=iou(u, v), hot_donor=iou(x.roll(10, 0), v), sites=mask.sum(1))
    for label, region in (("high", mask), ("low", ~mask), ("full", torch.ones_like(mask))):
        for key, value in (("a", a), ("dx", u), ("da", v), ("da2", w)):
            result[f"{label}_{key}"] = cosine(x, value, region)
        result[label+"_gain"] = result[label+"_da"] - result[label+"_a"]
    return result
