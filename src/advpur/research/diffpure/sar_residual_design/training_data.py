"""Training streams and controls with no validation/test statistics in normalization."""

import torch

from ....common.artifacts import json_hash
from . import cache, model, protocol as p
from .objectives import margin


def transform(pair, x, variant):
    if variant == "standard":
        return pair
    if variant == "filter":
        return model.filtered(x)
    if variant not in ("raw", "weak"):
        raise ValueError("Unexpected pair")
    # Recompute the candidate statistics. The probe features are unchanged.
    s = pair.strong if variant == "raw" else pair.light
    b, h = model.windows(x), model.windows(s)
    rb, rs, ub, us = model.decompose(b, h)
    f = torch.cat([rb, rs, (ub * us).mean(1, keepdim=True).clamp(0, 1),
                   pair.features[:, 3:5], model.rms(h - b)], 1)
    return model.Candidates(x, s, f)


def take(pair, ids):
    return model.Candidates(*(v[ids] for v in pair))


def concatenate(pairs):
    return model.Candidates(*(torch.cat(v) for v in zip(*pairs, strict=True)))


def standardization(pairs):
    """Weight corrupted and clean examples 3:1 in both first and second moments."""
    moments = []
    for field in pairs:
        for key, weight in (("observed", 0.75), ("clean", 0.25)):
            f = field[key].features
            var, mu = torch.var_mean(f, dim=(0, 2, 3), correction=0)
            moments.append((mu.double(), var.double(), weight / len(pairs)))
    mean = sum(w * m for m, _, w in moments)
    var = sum(w * (v + (m - mean).square()) for m, v, w in moments)
    return mean.float(), var.clamp_min(1e-12).sqrt().float()


def epoch_indices(n, epoch, batch, seed):
    if batch % 4 or batch < 4:
        raise ValueError("Batch must support 3:1 sampling")
    rng = torch.Generator().manual_seed(seed + epoch)
    clean_count, observed_count = batch // 4, batch * 3 // 4
    draws = (n + observed_count - 1) // observed_count
    order = torch.randperm(n, generator=rng)
    order = order[torch.arange(draws * observed_count) % n].view(draws, observed_count)
    clean = torch.randperm(n, generator=rng)
    clean = clean[torch.arange(draws * clean_count) % n].view(draws, clean_count)
    return torch.cat([order, clean], 1)


class Study:
    def __init__(self, cfg, plan, root, device):
        self.plan, self.root, self.device = plan, root, device
        data = p.development(cfg)
        cache.check_screen(data, plan)
        self.reader, _ = p.resources.frozen_reader(cfg, data, device)
        self.data = data
        self.clean, self.y, self.margins = {}, {}, {}
        for split, chips in data.items():
            self.clean[split] = chips.clean.to(device)
            self.y[split] = chips.labels.to(device)
            logits = p.scores(self.reader, self.clean[split])
            self.margins[split] = margin(logits, self.y[split])
            if not torch.equal(logits.argmax(1) == self.y[split], self.margins[split] > 0):
                raise ValueError("Tied clean logits require explicit handling")
        good = self.margins["train"]
        self.m0 = torch.quantile(good[good > 0], 0.5)
        self.base = {}
        self.variant = None
        registered = {}
        for split, chips, kind, seed in cache.groups(data, plan):
            path, stamp = cache.path_and_stamp(root, chips, split, kind, seed, plan["batch_generate"])
            pair = cache.checked(path, stamp, len(chips))
            registered[path.stem] = p.read(path.with_suffix(".json"))
            self.base.setdefault((split, seed), {})[kind] = model.Candidates(*(x.to(device) for x in pair))
        self.cache_id = json_hash(registered)
        self.prepare("standard")

    def prepare(self, variant):
        if self.variant == variant:
            return
        self.variant = variant
        self.train = []
        for (split, seed), groups in self.base.items():
            transformed = {}
            for k, pair in groups.items():
                if variant == "standard":
                    transformed[k] = pair
                else:
                    x = getattr(self.data[split], k)
                    transformed[k] = concatenate([
                        transform(take(pair, ids), x[ids].to(self.device), variant)
                        for ids in torch.arange(len(x)).split(64)
                    ])
            if split == "train":
                self.train.append(transformed)
            else:
                self.val = transformed
        if len(self.train) != 2:
            raise ValueError("Expected two training fields")
        self.mean, self.scale = standardization(self.train)

    def batches(self, epoch):
        tr = self.train[(epoch - 1) % 2]
        n = len(self.data["train"])
        size = self.plan["batch"]
        indices = epoch_indices(n, epoch, size, self.plan["network_seed"]).to(self.device)
        for idx in indices:
            adv, clean = idx.split([size * 3 // 4, size // 4])
            mix = concatenate([take(tr["observed"], adv), take(tr["clean"], clean)])
            yield mix, self.clean["train"][idx], self.y["train"][idx], self.margins["train"][idx]
