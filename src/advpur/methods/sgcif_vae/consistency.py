"""Compare the adapter to a separate, direct execution of unedited upstream text."""
from __future__ import annotations

from contextlib import contextmanager
import sys
import types

import torch

from .losses import Objective
from .model import OFFICIAL_CLASSES, SGCIFVAE, build_model
from .source import SOURCE, modules, provenance


@contextmanager
def _original_imports():
    source = modules()
    replacements = {}
    for name in ('model', 'model.sgcif', 'model.standard', 'utils'):
        module = types.ModuleType(name)
        module.__path__ = []
        replacements[name] = module
    replacements['model.standard'].opt_backbone = source.backbone.opt_backbone
    replacements['model.sgcif.vig'] = source.vig
    replacements['utils'].advt = source.support.advt
    replacements['utils'].trades = source.support.trades
    replacements['utils.hsic'] = source.hsic
    previous = {name: sys.modules.get(name) for name in replacements}
    try:
        sys.modules.update(replacements)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def original_definitions():
    with _original_imports():
        model, losses = {}, {}
        for file, namespace in [('training/model/sgcif/sg.py', model), ('training/loss_fns.py', losses)]:
            path = SOURCE/file
            exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), namespace)
    return model['SG_VGNN'], losses['CIFLoss']


def check_consistency(*, device='cpu', d=128, z=2048):
    original, original_loss = original_definitions()
    torch.manual_seed(666)
    a = original(d=d, z=z, with_classifier=True, mtype='resnet', task='MSTAR_SOC').to(device)
    torch.manual_seed(666)
    b = build_model({'d': d, 'z': z}, OFFICIAL_CLASSES).to(device)
    if a.state_dict().keys() != b.state_dict().keys():
        raise AssertionError('State key mismatch')
    for name, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)
    torch.manual_seed(7)
    x = torch.rand(2, 1, 128, 128, device=device)
    y = torch.tensor([1, 3], device=device)
    a.eval(); b.eval()
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    oa, ob = a(xa), b(xb)
    differences = []
    for left, right in zip(oa, ob):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        differences.append(float((left-right).abs().max().detach()))
    ga = torch.autograd.grad(oa[0].sum(), xa)[0]
    gb = torch.autograd.grad(ob[0].sum(), xb)[0]
    torch.testing.assert_close(ga, gb, rtol=0, atol=0)
    if not torch.isfinite(gb).all() or gb.abs().sum() == 0:
        raise AssertionError('Missing input gradients')
    wrapped = SGCIFVAE(b, list(range(10))).eval()
    with torch.no_grad():
        torch.testing.assert_close(wrapped(x), b(x)[0], rtol=0, atol=0)
        batch_difference = float((wrapped(x[:1])-wrapped(x)[:1]).abs().max())
    losses = {}
    for variant in ('at', 'tr'):
        # Each pair starts with the same BN state and RNG, including TR's three draws.
        b.load_state_dict(a.state_dict())
        a.train(); b.train()
        upstream = original_loss(alpha=.1, beta=1., lam=.1, at_method='at' if variant == 'at' else 'trades', dim=z)
        adapted = Objective(dict(alpha=.1, beta=1., lam=.1, variant=variant, objective='released'), z)
        torch.manual_seed(19)
        original_total, original_logits = upstream(a, x, (x+.01).clamp(0, 1), y)
        torch.manual_seed(19)
        total, logits = adapted(b, x, (x+.01).clamp(0, 1), y)
        torch.testing.assert_close(original_total, total, rtol=0, atol=0)
        torch.testing.assert_close(original_logits, logits, rtol=0, atol=0)
        gradient_a = torch.autograd.grad(original_total, a.fc21.weight)[0]
        gradient_b = torch.autograd.grad(total, b.fc21.weight)[0]
        torch.testing.assert_close(gradient_a, gradient_b, rtol=0, atol=0)
        losses[variant] = {'total_max_abs_difference': float((original_total-total).abs().detach()),
                           'fc21_gradient_max_abs_difference': float((gradient_a-gradient_b).abs().max()),
                           'components': adapted.last}
    return {'passed': True, 'scope': 'numerical implementation consistency, not trained robustness',
            'model': {'d': d, 'z': z, 'parameters': sum(p.numel() for p in b.parameters())},
            'device': str(device), 'eval_tensor_max_abs_differences': differences,
            'input_gradient_max_abs_difference': float((ga-gb).abs().max()),
            'batch1_vs_batch2_max_abs_difference_random_model': batch_difference,
            'losses': losses, 'source': provenance()}
