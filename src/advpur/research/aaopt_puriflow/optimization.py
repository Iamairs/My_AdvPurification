"""Image-space optimization components shared by AAOpt and ScoreOpt-O."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def adam(x, grad, state, lr):
    """Functional Adam. At a zero second moment use the continuous zero-update value."""
    m, v, step = state
    step += 1
    m = 0.9*m + (1-0.9)*grad
    v = 0.999*v + (1-0.999)*grad.square()
    variance = v / (1-0.999**step)
    scale = torch.where(variance == 0, 0, variance.masked_fill(variance == 0, 1).sqrt())
    return x - lr*(m/(1-0.9**step))/(scale+1e-8), (m, v, step)


def predict(net, *args):
    if torch.is_grad_enabled() and args[0].requires_grad:
        return checkpoint(net, *args, use_reentrant=False, preserve_rng_state=False)
    return net(*args)


class AdditiveVP(nn.Module):
    """Use a VP epsilon model for additive noise sigma, at the nearest discrete noise label."""
    def __init__(self, net):
        super().__init__()
        self.net = net.eval().requires_grad_(False)
        beta = torch.linspace(1e-4, .02, 1000, dtype=torch.float64)
        alpha = (1-beta).cumprod(0)
        self.register_buffer("sigma", ((1-alpha)/alpha).sqrt())

    def forward(self, z, sigma):
        index = (self.sigma-sigma).abs().argmin()
        state = z * (1+sigma.square()).rsqrt()
        eps = self.net(state, index.expand(len(z)))[:, :z.shape[1]]
        return z - sigma*eps
