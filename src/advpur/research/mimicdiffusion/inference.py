"""Load a native-sized purifier, independently of test images and classifiers."""
from __future__ import annotations

from . import calibration, edm, experiment, resources as r, sampler, variants


def model(dataset, method="public", device="cpu"):
    if dataset not in r.DATASETS:
        raise ValueError(dataset)
    arch = (128, 1) if dataset == "mstar" else (32, 3)
    public = {**experiment.public_methods(dataset), **variants.controls(dataset)}
    if method == calibration.NAME:
        selected = r.sar.read_json(r.DOC / dataset / "selection.json")
        public[method], _, _ = calibration.recipe(selected)
    equations = variants.equation_methods(dataset)
    if method in public and public[method] is not None:
        net, _, _ = r.prior(dataset, device)
        return sampler.MimicDiffusion(net, *arch, public[method]).eval()
    if method not in equations or method == "sum":
        raise ValueError("Choose public, vp_cubic, vp_window, spatial, scaled (MSTAR) or edm_public (CIFAR)")
    if dataset == "cifar10":
        net, _ = edm.load(device)
    else:
        net, _, _ = r.prior(dataset, device)
    return sampler.MimicDiffusion(net, *arch, equations[method], edm=dataset == "cifar10").eval()
