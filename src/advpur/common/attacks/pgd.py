from __future__ import annotations

import torch
from torch.nn import functional as F


def loss_vector(logits, labels, kind="ce"):
    if kind == "ce":
        return F.cross_entropy(logits, labels, reduction="none")
    correct = logits.gather(1, labels[:, None]).squeeze(1)
    other = logits.masked_fill(F.one_hot(labels, logits.shape[1]).bool(), -torch.inf).amax(1)
    if kind == "margin":
        return other - correct
    if kind == "dlr":
        if logits.shape[1] < 3:
            raise ValueError("DLR requires >=3 classes")
        ordered = logits.sort(dim=1).values
        return (other - correct) / (ordered[:, -1] - ordered[:, -3]).clamp_min(1e-12)
    raise ValueError(f"Unknown attack loss: {kind}")


def project(delta, epsilon, norm):
    if norm == "linf":
        return delta.clamp(-epsilon, epsilon)
    if norm == "l2":
        length = delta.flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
        return delta * (epsilon / length).clamp(max=1).view(-1, 1, 1, 1)
    raise ValueError(f"Unsupported threat norm {norm}")


@torch.no_grad()
def mean_logits(model, x, repeats=1):
    if repeats < 1:
        raise ValueError("prediction repeats must be positive")
    result = None
    for _ in range(repeats):
        logits = model(x)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite prediction logits")
        result = logits if result is None else result + logits
    result = result / repeats
    if not torch.isfinite(result).all():
        raise FloatingPointError("Non-finite mean prediction logits")
    return result


def pgd_eot(model, x, labels, config):
    """Untargeted full-chain PGD, serial EOT, per-example best-over-iterations/restarts.

    Gradients average losses, not logits. Best-candidate decisions prioritize observed
    errors, then expected loss. All random draws remain fresh; no fixed-seed shortcut.
    """
    epsilon = float(config["epsilon"])
    step = float(config["step_size"])
    steps, eot, restarts = (int(config[k]) for k in ("steps", "eot", "restarts"))
    norm = config["norm"]
    if norm not in {"linf", "l2"}:
        raise ValueError(f"Unsupported threat norm {norm}")
    if epsilon < 0 or step <= 0 or steps < 0 or min(eot, restarts) < 1:
        raise ValueError("Invalid PGD/EOT parameters")
    x = x.detach()
    best = x.clone()
    best_loss = torch.full((len(x),), -torch.inf, device=x.device)
    best_failed = torch.zeros(len(x), device=x.device, dtype=torch.bool)
    for restart in range(restarts):
        delta = torch.zeros_like(x)
        if config.get("random_start", True):
            if norm == "linf":
                delta.uniform_(-epsilon, epsilon)
            else:
                delta.normal_()
                delta = delta / delta.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
                radius = torch.rand((len(x), 1, 1, 1), device=x.device).pow(1 / x[0].numel())
                delta = delta * epsilon * radius
        candidate = (x + delta).clamp(0, 1).detach()
        for iteration in range(steps + 1):
            leaf = candidate.detach().requires_grad_(iteration < steps)
            gradient = torch.zeros_like(x)
            losses = torch.zeros(len(x), device=x.device)
            logits_average = None
            for _ in range(eot):
                with torch.set_grad_enabled(iteration < steps):
                    logits = model(leaf)
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError("Non-finite attack logits")
                    loss = loss_vector(logits, labels, config.get("loss", "ce"))
                    if not torch.isfinite(loss).all():
                        raise FloatingPointError("Non-finite attack loss")
                    if iteration < steps:
                        grad = torch.autograd.grad(loss.sum(), leaf, allow_unused=False)[0]
                        if not torch.isfinite(grad).all():
                            raise FloatingPointError("Non-finite attack gradient")
                        gradient += grad.detach() / eot
                losses += loss.detach() / eot
                logits_average = logits.detach() / eot if logits_average is None else logits_average + logits.detach() / eot
            failed = logits_average.argmax(1).ne(labels)
            improve = (failed & ~best_failed) | ((failed == best_failed) & (losses > best_loss))
            best = torch.where(improve[:, None, None, None], candidate, best)
            best_loss = torch.where(improve, losses, best_loss)
            best_failed = torch.where(improve, failed, best_failed)
            if iteration == steps:
                break
            direction = gradient.sign() if norm == "linf" else gradient / gradient.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
            candidate = (x + project(candidate + step * direction - x, epsilon, norm)).clamp(0, 1).detach()
    delta = best - x
    measured = delta.flatten(1).abs().amax(1) if norm == "linf" else delta.flatten(1).norm(dim=1)
    if (measured > epsilon + 2e-6).any():
        raise AssertionError("Attack violated perturbation budget")
    return best.detach()
