"""Pinned official AutoAttack, including its randomized-defense preset."""
from __future__ import annotations

import math

import torch

from ..models.upstream import autoattack_class


def autoattack(model, x, labels, config, *, profile, seed, log_path=None):
    norm = config["norm"]
    upstream_norm = {"linf": "Linf", "l2": "L2"}.get(norm)
    if upstream_norm is None:
        raise ValueError("AutoAttack norm must be linf or l2")
    epsilon = float(config["epsilon"])
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("AutoAttack epsilon must be finite and positive")
    version = config.get("version", "rand")
    if version not in {"rand", "standard"}:
        raise ValueError("Use an official rand or standard AA preset")
    attacker = autoattack_class()(model, norm=upstream_norm, eps=epsilon, seed=int(seed),
                                  version=version, device=x.device, verbose=False,
                                  log_path=str(log_path) if log_path else None)
    square_only=config.get('attacks_to_run')==['square']
    if config.get('attacks_to_run') and not square_only:
        raise ValueError('Only an explicitly labelled official Square-only diagnostic can override AA components')
    if square_only:
        if version!='standard': raise ValueError('Square-only uses the official standard Square settings')
        queries=int(config.get('queries',5000))
        if queries<1 or (profile!='smoke' and queries<5000):
            raise ValueError('Formal Square-only requires at least 5000 queries')
        attacker.attacks_to_run=['square']
        attacker.square.n_queries=queries
    defaults = {"iterations": 100, "eot": 20 if version == "rand" else 1, "restarts": 1}
    if profile != "smoke" and any(int(config.get(key, value)) < value for key, value in defaults.items()):
        raise ValueError("Reduced AA iterations/EOT/restarts are smoke only; do not relabel weakened AA as formal")
    attacker.apgd.n_iter = int(config.get("iterations", defaults["iterations"]))
    attacker.apgd.eot_iter = int(config.get("eot", defaults["eot"]))
    attacker.apgd.n_restarts = int(config.get("restarts", defaults["restarts"]))
    adversarial = attacker.run_standard_evaluation(x.detach(), labels.detach(), bs=len(x)).detach()
    delta = (adversarial - x).flatten(1)
    if not torch.isfinite(adversarial).all() or adversarial.min() < -1e-6 or adversarial.max() > 1+1e-6:
        raise AssertionError("AA produced invalid pixels")
    measured = delta.abs().amax(1) if norm == "linf" else delta.norm(p=2, dim=1)
    if measured.gt(epsilon + 2e-6).any():
        raise AssertionError(f"AA violated the {upstream_norm} threat budget")
    return adversarial, {"algorithm": "official_autoattack_square_only" if square_only else "official_autoattack", "version": version,
                         "norm": upstream_norm, "epsilon": epsilon,
                         "attacks": attacker.attacks_to_run, "eot": attacker.apgd.eot_iter,
                         "iterations": attacker.apgd.n_iter, "restarts": attacker.apgd.n_restarts,
                         'square_queries':attacker.square.n_queries if square_only else None,
                         "final_decision": "upstream single-draw AA search; project independently re-evaluates with configured prediction_repeats"}
