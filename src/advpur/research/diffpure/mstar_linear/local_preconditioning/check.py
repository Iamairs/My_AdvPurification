"""End-to-end gradient smoke, not an adaptive robustness estimate."""
from __future__ import annotations

import torch

from .....common.artifacts import atomic_json
from .....common.evaluation.arithmetic import evaluation_arithmetic
from .. import readout, resources
from . import controls, fit, protocol as p


def score(reader, image):
    logits = reader(image)
    return logits[0, 0]-logits[0].mean()


def check(net, reader, y, fields, level):
    if any(v.requires_grad for m in (net, reader) for v in m.parameters()):
        raise ValueError("Expected frozen checkpoints")
    x = y.detach().requires_grad_()
    with torch.no_grad():
        expected = net(x, fields[0], level)
    outputs = []
    grads = []
    for field in fields:
        output = net(x, field, level)
        grad, = torch.autograd.grad(score(reader, output), x)
        grads.append(grad)
        outputs.append(output.detach())
    torch.testing.assert_close(outputs[0], expected, rtol=0, atol=0)
    grad = torch.stack(grads).mean(0)
    if not grad.isfinite().all() or grad.norm() <= 0 or (outputs[0]-y).abs().max() == 0:
        raise ValueError("Invalid full-chain gradient")
    # The same fields and order for both sides of each central difference.
    direction = grad/grad.norm()
    mask = (x > .02) & (x < .98)
    direction = direction*mask
    expected_derivative = (direction*grad).sum()
    errors = []
    with torch.no_grad():
        for h in (.01, .003, .001):
            def average(v):
                return torch.stack([score(reader, net(v, z, level)) for z in fields]).double().mean()
            fd = (average(x+h*direction)-average(x-h*direction))/(2*h)
            errors.append(dict(h=h, numerical=float(fd), relative_error=float(
                (fd-expected_derivative).abs()/expected_derivative.abs().clamp_min(1e-8))))
    return dict(eot=len(fields), exact_forward=True, input_gradient=float(grad.norm()),
                finite_difference=errors, analytical=float(expected_derivative),
                output_max_shift=float((outputs[0]-y).abs().max()),
                field_sensitivity=float((outputs[0]-outputs[-1]).abs().mean()))


def run(cfg, data, device, methods):
    original = data["val"]
    y = original.observed[:1].to(device)
    seeds = (524811, 537852)
    fields = [readout.fields(y, seed, 1, device).to(device) for seed in seeds]
    reader, _ = resources.frozen_reader(cfg, data, device)
    level = cfg["local_preconditioning"]["level"]
    with evaluation_arithmetic("strict_fp32") as arithmetic:
        for method in methods:
            loader = controls.load if method in controls.BASELINES else fit.load
            net = loader(cfg, data, method, device)
            result = check(net, reader, y, fields, level)
            errors = [v["relative_error"] for v in result["finite_difference"]]
            result.update(scope="validation_gradient_smoke_only", arithmetic=arithmetic, level=level,
                          id=original.ids[0], seeds=seeds, method=method, weights=p.tensor_digest(net.state_dict().values()))
            atomic_json(p.RESULTS/"gradients"/(method+".json"), result)
            print(method, result["input_gradient"], errors, flush=True)
            del net
