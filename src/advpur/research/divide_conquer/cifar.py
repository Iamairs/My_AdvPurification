"""Serialized CIFAR protocol from the authors' two-rank evaluation script."""
from __future__ import annotations

from dataclasses import replace

import torch
from torch.nn import functional as F

from . import sampler as dc
from ..diffpure.reference_mechanism.image_measures import structural_similarity


def plans(cfg, variant):
    primary = dc.Plan(**cfg["sampler"])
    settings = {
        "dc200": primary,
        "u100": dc.Plan(mode="uniform", high=100, grid=primary.grid),
        "u200": dc.Plan(mode="uniform", high=200, grid=primary.grid),
        "shift200": replace(primary, mode="shift"),
        "empty200": replace(primary, mode="empty"),
        "nojumps200": replace(primary, jumps=0),
    }
    selected = settings[variant]
    return selected, replace(selected, grid=cfg["proxy_grid"])


def batches(n, batch):
    """Concatenate corresponding DistributedSampler rank 0 and 1 batches in time."""
    if n % (2*batch):
        raise ValueError("Both serialized ranks must have complete batches")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    ranks = [order[rank::2].split(batch) for rank in range(2)]
    return [indices for pair in zip(*ranks) for indices in pair]


def proxy_grad(defense, x, labels, mask):
    # Only the short proxy is differentiated here. The exact defense still has
    # a separate differentiable forward with checkpointing for the long path.
    x = x.detach().requires_grad_(True)
    result = dc.sample(defense.model, x, defense.plan, mask, use_checkpoint=False)
    ce = F.cross_entropy(defense.reader(result), labels, reduction="sum")
    return torch.autograd.grad(ce, x)[0].detach()


def eot_update(defense, x, clean, y, params, evaluate=proxy_grad):
    # The selector is deterministic for the current input, so these EOT paths
    # can share one mask within a single iteration. Recompute after each update.
    mask = defense.mask(x)
    total = torch.zeros_like(x)
    for _ in range(params["eot"]):
        total += evaluate(defense, x, y, mask)
    grad = total / params["eot"]
    z = x + params["step_size"] * grad.sign()
    radius = params["epsilon"]
    return (clean + (z-clean).clamp(-radius, radius)).clamp(0, 1).detach()


def pgd(defense, clean, y, params, *, evaluate=proxy_grad, report=None):
    if params["random_start"] or min(params["iterations"], params["eot"]) < 1:
        raise ValueError("Released PGD initializes at the input and requires positive budgets")
    x = clean.clone()
    for iteration in range(1, params["iterations"]+1):
        x = eot_update(defense, x, clean, y, params, evaluate)
        if report:
            report(iteration, x)
    if (not x.isfinite().all() or x.min() < 0 or x.max() > 1 or
            (x-clean).abs().max() > params["epsilon"] + 1e-7):
        raise RuntimeError("Invalid input or L-infinity budget")
    return x


class ReplayGradient:
    """Replay the same static-shape computation, with fresh CUDA RNG per call.

    Data, labels and masks are copied into the graph for every evaluation.
    The eager path is always available on machines without graph support.
    """
    def __init__(self, defense, x, y):
        self.defense = defense
        self.x, self.y = x.clone(), y.clone()
        self.mask = defense.mask(x)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                proxy_grad(defense, self.x, self.y, self.mask)
        torch.cuda.current_stream().wait_stream(stream)
        # Check a changed input and labels too. Compute eager references
        # before capture to avoid reserving two activation pools on a shared GPU.
        checks = []
        for z, labels in [(x, y), (x.flip(-1), y.roll(1))]:
            mask = defense.mask(z)
            state = torch.cuda.get_rng_state()
            expected = proxy_grad(defense, z, labels, mask)
            checks.append((z, labels, mask, state, expected, torch.cuda.get_rng_state()))
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        with torch.cuda.graph(self.graph, stream=stream):
            self.value = proxy_grad(defense, self.x, self.y, self.mask)
        self.audit = []
        for z, labels, mask, state, expected, expected_state in checks:
            torch.cuda.set_rng_state(state)
            actual = self(defense, z, labels, mask)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
            if not torch.equal(actual.sign(), expected.sign()):
                raise ValueError("Captured gradient signs differ from eager execution")
            if not torch.equal(expected_state, torch.cuda.get_rng_state()):
                raise ValueError("Incorrect RNG advancement in CUDA replay")
            self.audit.append(dict(max_abs=float((actual-expected).abs().max()),
                                   sign_mismatch=int((actual.sign() != expected.sign()).sum())))

    def __call__(self, defense, x, y, mask):
        if defense is not self.defense or self.x.shape != x.shape:
            raise ValueError("Changed gradient model or batch geometry")
        self.x.copy_(x)
        self.y.copy_(y)
        if self.mask is not None:
            self.mask.copy_(mask)
        self.graph.replay()
        return self.value


def vote(predictions, classes=10):
    """Per-image plurality. Like torch.max in the script, resolve ties by lowest index."""
    counts = F.one_hot(predictions, num_classes=classes).sum(0)
    return counts.argmax(1), counts


@torch.no_grad()
def predict(defense, x, clean, repeats):
    mask = defense.mask(x)
    predictions, err, ssim = [], [], []
    for i in range(repeats):
        image = dc.sample(defense.model, x, defense.plan, mask)
        logits = defense.reader(image)
        predictions.append(logits.argmax(1))
        err.append((image-clean).square().flatten(1).mean(1).sqrt()*255)
        ssim.append(structural_similarity(image.flatten(0, 1)[:, None],
                                          clean.flatten(0, 1)[:, None]).view(len(x), -1).mean(1))
        if i == 0:
            first = image.cpu()
    predictions = torch.stack(predictions)
    voted, counts = vote(predictions)
    rmse, fidelity = torch.stack(err), torch.stack(ssim)
    if not (rmse.isfinite().all() and fidelity.isfinite().all() and logits.isfinite().all()):
        raise ValueError("Non-finite sample or output")
    return dict(mask=None if mask is None else mask.cpu(), first=first, predictions=predictions.cpu(),
                voted=voted.cpu(), counts=counts.cpu(), rmse=rmse.cpu(), ssim=fidelity.cpu())
