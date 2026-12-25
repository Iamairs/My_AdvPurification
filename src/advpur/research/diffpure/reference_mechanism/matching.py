"""Post-hoc direction comparisons at the same per-image distance from a common baseline."""
import torch


def equal_displacements(start, images):
    if not images or any(v.shape != start.shape for v in images.values()):
        raise ValueError("Expected paired images")
    norms = {k: (v-start).flatten(1).norm(dim=1) for k, v in images.items()}
    smallest = torch.stack(list(norms.values())).amin(0)
    return {k: start+(v-start)*(smallest/norms[k].clamp_min(1e-12))[:, None, None, None]
            for k, v in images.items()}
