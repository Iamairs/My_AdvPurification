"""ADBM bridge trajectory for an externally supplied clean/observed pair."""

import torch


def bridge_noise(process, clean, observed, gaussian, times, endpoint):
    """Encode the bridge state using the native diffusion epsilon parameterization.

    endpoint and times are zero-based schedule indices. At the endpoint,
    q(clean, bridge_noise) equals q(observed, gaussian).
    """
    alphas = torch.as_tensor(process.alphas_cumprod, device=clean.device, dtype=clean.dtype)
    alpha_t = alphas[times]
    alpha_endpoint = alphas[endpoint]
    coefficient = alpha_endpoint / (1 - alpha_endpoint) * ((1 - alpha_t) / alpha_t).sqrt()
    return gaussian + coefficient.view(-1, 1, 1, 1) * (observed - clean)
