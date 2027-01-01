"""Deployment needs only the frozen prior, local weights, and an input in [0,1]."""

from . import model, protocol as p, train

PRIMARY = "standard_dual_dynamic_100"


def load_model(device="cpu", name=PRIMARY):
    """Load a locally trained mixer. The caller owns the seed and autograd mode."""
    cfg, _, root = p.setup()
    net, trial = train.load(root, name, device)
    pur = None if trial.pair == "filter" else p.diffusion(cfg, device)
    return model.ResidualPurifier(pur, net, trial.pair).eval()
