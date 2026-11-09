"""Pinned official AutoAttack, including its randomized-defense preset."""
from __future__ import annotations

import torch

from ..models.upstream import autoattack_class


def autoattack(model, x, labels, config, *, profile, seed, log_path=None):
    if config["norm"] != "linf":
        raise ValueError("This baseline protocol fixes AA to Linf; extend explicitly for another threat")
    version = config.get("version", "rand")
    if version not in {"rand", "standard"}:
        raise ValueError("Use an official rand or standard AA preset")
    attacker = autoattack_class()(model, norm="Linf", eps=float(config["epsilon"]), seed=int(seed),
                                  version=version, device=x.device, verbose=False,
                                  log_path=str(log_path) if log_path else None)
    defaults = {"iterations": 100, "eot": 20 if version == "rand" else 1, "restarts": 1}
    if profile != "smoke" and any(int(config.get(key, value)) < value for key, value in defaults.items()):
        raise ValueError("Reduced AA iterations/EOT/restarts are smoke only; do not relabel weakened AA as formal")
    attacker.apgd.n_iter = int(config.get("iterations", defaults["iterations"]))
    attacker.apgd.eot_iter = int(config.get("eot", defaults["eot"]))
    attacker.apgd.n_restarts = int(config.get("restarts", defaults["restarts"]))
    adversarial = attacker.run_standard_evaluation(x.detach(), labels.detach(), bs=len(x)).detach()
    delta = adversarial-x
    if not torch.isfinite(adversarial).all() or adversarial.min() < -1e-6 or adversarial.max() > 1+1e-6:
        raise AssertionError("AA produced invalid pixels")
    if delta.abs().flatten(1).amax(1).gt(float(config["epsilon"])+2e-6).any():
        raise AssertionError("AA violated the threat budget")
    return adversarial, {"algorithm": "official_autoattack", "version": version,
                         "attacks": attacker.attacks_to_run, "eot": attacker.apgd.eot_iter,
                         "iterations": attacker.apgd.n_iter, "restarts": attacker.apgd.n_restarts,
                         "final_decision": "upstream single-draw AA search; project independently re-evaluates with configured prediction_repeats"}
