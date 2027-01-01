"""Check that the deployed image-only path matches the shared evaluation and gives real gradients."""

import torch

from . import cohort, compare, model, protocol as p
from .inference import load_model
from .objectives import margin


def run(cfg, plan, root, device):
    lock = compare.register()
    system = compare.Comparison(cfg, root, device, lock)
    val = p.development(cfg)["val"]
    z = p.noise(val, plan["fields"]["val"])[:2].to(device)
    a, y = val.observed[:2].to(device), val.labels[:2].to(device)
    with torch.no_grad():
        views, direct, gates = system.images(a, z)
        if len(direct) != 3 or set(gates) != {"Q", "texture"}:
            raise ValueError("Missing readouts")
        outputs = compare.evaluate(system.nets, views, val.clean[:2].to(device), a)
        if any(not v["quality"].isfinite().all() for v in outputs.values()):
            raise ValueError("Invalid quality values")
        for key, (mixer, trial) in system.mixers.items():
            q = model.ResidualPurifier(system.pur, mixer, trial.pair)(a, z)
            torch.testing.assert_close(views[key], q, atol=0, rtol=0)
    deployed = load_model(device)
    if deployed.training or any(v.requires_grad for v in deployed.parameters()):
        raise ValueError("Expected frozen deployment")
    calls = []
    hook = deployed.purifier.model.register_forward_hook(lambda net, args, out: calls.append(int(args[1][0])))
    try:
        x = a.detach().requires_grad_(True)
        q = deployed(x, z)
    finally:
        hook.remove()
    if calls != [1, 1, *model.mechanism.schedule(system.pur)[0]]:
        raise ValueError("Unexpected forward schedule")
    torch.testing.assert_close(q, views["Q"], atol=0, rtol=0)
    m = margin(system.nets["resnet18"](q), y)
    grad, = torch.autograd.grad(m.sum(), x)
    norms = grad.flatten(1).norm(dim=1)
    if not (norms.isfinite() & (norms > 0)).all():
        raise ValueError("Missing full-chain input gradient")
    # Compare the gradient against a central difference along a smooth, interior-pixel direction.
    step = 1e-4
    direction = grad.sign() * ((x > 2 * step) & (x < 1 - 2 * step))
    analytic = (grad * direction).flatten(1).sum(1)
    with torch.no_grad():
        def response(offset):
            return margin(system.nets["resnet18"](deployed(x + offset * direction, z)), y)

        numerical = (response(step) - response(-step)) / (2 * step)
    if not numerical.isfinite().all() or (numerical * analytic <= 0).any():
        raise ValueError("Input derivative sign check failed")
    data = dict(scope="validation implementation checks only", validation_ids=val.ids[:2], calls=calls,
                frozen=True, agrees_with_standalone=list(system.mixers), gradient_norm=norms.tolist(),
                finite_difference_step=step, directional_derivative=analytic.tolist(),
                central_difference=numerical.tolist(), exact_deployed_output=True,
                relative_difference=((numerical - analytic).abs() / analytic.abs()).tolist())
    cohort.register(cohort.DOC / "gradient.json", data)
    print("verified", data, flush=True)


def finish(cfg, plan, root, device):
    """Sequential study. No subprocesses, additional GPUs, or background watchers."""
    from . import readers

    readers.fit(cfg, plan, root, device)
    run(cfg, plan, root, device)
    torch.cuda.empty_cache()
    compare.run(cfg, plan, root, device)
