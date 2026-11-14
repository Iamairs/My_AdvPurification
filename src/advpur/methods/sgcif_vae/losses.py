"""Released objective, and an explicitly separate interpretation of the paper objective."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .source import modules


def paper_hsic(x, y, sigma):
    def centered(value):
        n = len(value)
        # Paper kernel omits the released feature-dimension factor.
        dist = modules().hsic.distmat(value)
        kernel = torch.exp(-dist / (2 * sigma**2))
        return kernel @ (torch.eye(n, device=value.device, dtype=value.dtype) - 1/n)
    k, l = centered(x), centered(y)
    denominator = ((k*k.T).mean() * (l*l.T).mean()).sqrt()
    if not torch.isfinite(denominator) or denominator <= 0:
        raise FloatingPointError('Paper normalized HSIC is degenerate; no silent epsilon stabilization')
    return (k*l.T).mean()/denominator


class Objective(nn.Module):
    def __init__(self, settings, dim):
        super().__init__()
        self.settings, self.dim = settings, dim
        self.last = {}

    def forward(self, model, x, x_adv, labels):
        cfg = self.settings
        if len(x) < 2:
            raise ValueError('SGCIF-VAE training needs batch>=2 for BN/normalized HSIC')
        latent = []
        handle = None
        if cfg['objective'] == 'paper_objective':
            handle = model.fc21.register_forward_pre_hook(lambda _, args: latent.append(args[0]))
        try:
            if cfg['variant'] == 'at':
                ce, out = modules().support.advt(model, x_adv, labels)
            else:
                # Preserve released TR call order and three independent VAE draws.
                ce, out = modules().support.trades(model, x, x_adv, labels, mu=1.)
        finally:
            if handle is not None:
                handle.remove()
        logits, hi, xi, mu, logvar = out
        kl = -.5 * (1 + logvar - mu.square() - logvar.exp()).sum() / (len(x) * 3 * self.dim)
        if cfg['objective'] == 'released':
            hsic = modules().hsic.hsic_normalized
            first = hsic(hi, x_adv.flatten(1), sigma=5, use_cuda=True)
            second = hsic(hi, xi.flatten(1), sigma=5, use_cuda=True)
        elif cfg['objective'] == 'paper_objective':
            # The first call in either AT/TR is the adversarial branch used by CDVL/BDIB.
            first = paper_hsic(latent[0], x_adv.flatten(1), 5.)
            second = paper_hsic(latent[0], xi.flatten(1), 5.)
        else:
            raise ValueError('Unknown SGCIF-VAE objective')
        bdib = first - float(cfg['lam']) * second
        a, b = float(cfg['alpha']), float(cfg['beta'])
        # Keep upstream's left-to-right additions (even reassociation changes FP32).
        total = ce + a*bdib + b*kl if cfg['objective'] == 'released' else ce + a*kl + b*bdib
        if not torch.isfinite(total):
            raise FloatingPointError('Non-finite SGCIF-VAE objective')
        self.last = {key: float(value.detach()) for key, value in
                     dict(total=total, classification=ce, kl=kl, bdib=bdib,
                          hsic_input=first, hsic_reconstruction=second).items()}
        return total, logits
