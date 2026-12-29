"""Test whether a proxy for the original chip can predict the clean transformation bias."""
from __future__ import annotations

import torch

from . import first_geometry as fg, first_local as local


def transport(observation, proxy, proxy_view):
    """Subtract the change on a proxy chip under the same noise as the observation."""
    if not observation.shape == proxy.shape == proxy_view.shape:
        raise ValueError("Mismatched bias estimate")
    return (proxy+(observation-proxy_view)).clamp(0, 1)


def variants(model, inputs, field, independent, params):
    """No clean input, test label or classifier output is used to produce these images."""
    process, net = model.purifier.process, model.purifier.noise_model

    def view(x, z):
        return fg.estimate(process, net, x, z, 100, 180)

    estimate = view(inputs, field)
    pair = .5*(estimate+view(inputs, -field))
    features = torch.cat([local.local_stats(x) for x in (inputs, pair)], 1)
    filtered = local.correct(inputs, features, params)
    ddim = model.generate(inputs, field)
    return dict(input=inputs, first=estimate, local=filtered, ddim=ddim,
                via_local=transport(estimate, filtered, view(filtered, field)),
                via_ddim=transport(estimate, ddim, view(ddim, field)),
                via_ddim_other=transport(view(inputs, independent), ddim, view(ddim, independent)))


def separate(delta, response):
    """Offline decomposition. Only the component along the true input difference is flipped."""
    d, r = (v.flatten(1).double() for v in (delta, response))
    power = d.square().sum(1)
    if delta.shape != response.shape or power.min() <= 0:
        raise ValueError("Expected valid paired differences")
    gain = (d*r).sum(1)/power
    parallel = (gain[:, None]*d).reshape_as(delta).to(delta)
    orthogonal = response-parallel
    return gain, dict(response=response, parallel=parallel, orthogonal=orthogonal,
                      flip_parallel=orthogonal-parallel)
