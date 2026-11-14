"""First-order evaluation caches for the frozen, deterministic SGCIF eval graph.

All original batch-dependent decoder/xi BN operations still see the full cohort.
Only independent encoder/classifier work and identical deterministic EOT VJPs
are reused. Training and higher-order differentiation are intentionally rejected.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

import torch
from torch import nn

from .model import SGCIFVAE
from ...common.config import ROOT, resolve_path
from ...common.artifacts import file_hash
from ...common.evaluation.arithmetic import arithmetic_identity


def verify_optimization(settings, system, x, profile, checkpoint_sha256=None, manifest_sha256=None):
    if not any(settings.get(k,False) for k in ('encoded_companions','deterministic_vjp')):
        return
    if profile=='smoke' and not settings.get('validation_report'):
        return
    if not settings.get('validation_report'):
        raise ValueError('Formal cached AA requires checkpoint/device numerical validation')
    report=json.loads(resolve_path(settings['validation_report']).read_text(encoding='utf-8'))
    from .source import provenance
    expected={'format':'sgcif_vae_attack_cache_validation_v1','checkpoint_sha256':checkpoint_sha256,
              'manifest_sha256':manifest_sha256,'output_order':system.output_order.tolist(),
              'device':str(x.device),'torch':str(torch.__version__),
              'cache_source_sha256':file_hash(ROOT/'src/advpur/methods/sgcif_vae/attack_cache.py'),
              'source':provenance(),'tested_losses':['ce','margin'],'tested_modes':['no_grad','grad'],
              'tested_class_indices':list(range(len(system.output_order))),
              'source_valid':True,'validation_complete':True,'native_arithmetic_repeatable':True,'passed':True}
    expected['arithmetic']=arithmetic_identity()
    expected['device_name']=torch.cuda.get_device_name(x.device) if x.device.type=='cuda' else 'cpu'
    if not checkpoint_sha256 or not manifest_sha256 or any(report.get(k)!=v for k,v in expected.items()):
        raise ValueError('AA cache validation differs from the current checkpoint/device/code/data')
    if len(x) not in report.get('tested_cohort_sizes', []):
        raise ValueError('AA cache validation did not test this original cohort size')
    for key,flag in (('encoded_companions','encoded_companions_valid'),('deterministic_vjp','deterministic_vjp_valid')):
        if settings.get(key,False) and not report.get(flag,False):
            raise ValueError('Requested attack optimization failed numerical validation: '+key)


def _versions(model):
    return tuple(t._version for t in (*model.parameters(), *model.buffers()))


def _frozen_eval(model):
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Attack cache requires a frozen eval-only model')


class EncodedCohort:
    """Cache clean companions before the first batch-dependent decoder operation."""
    def __init__(self, system, clean):
        if not isinstance(system, SGCIFVAE):
            raise TypeError('Encoded cohort optimization is specific to the pinned SGCIF-VAE graph')
        _frozen_eval(system)
        # These branches must remain independent across rows in eval. The decoder
        # and xi_bn are deliberately excluded from this independence requirement.
        for branch in (system.net.encoder, system.net.bnlayer, system.net.classifier):
            for module in branch.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm) and not module.track_running_stats:
                    raise ValueError('An encoder/classifier BN is batch-dependent; cannot cache that branch')
        self.system, self.clean = system, clean.detach().clone()
        self.version = _versions(system)
        with torch.no_grad():
            _, mu, _ = system.net.encode(self.clean)
            self.projected = system.net.fc21(mu).detach()
        self.forwards = 0

    def check(self):
        _frozen_eval(self.system)
        if self.version != _versions(self.system):
            raise ValueError('Model parameters/buffers changed after preparing the cohort')

    def target(self, index):
        if not 0 <= index < len(self.clean):
            raise IndexError('Target outside original cohort')
        return EncodedTarget(self, index)


class EncodedTarget(nn.Module):
    def __init__(self, cohort, index):
        super().__init__()
        self.cohort, self.index = cohort, index

    def forward(self, candidates):
        c, i = self.cohort, self.index
        c.check()
        net, results = c.system.net, []
        for candidate in candidates:
            x = candidate[None]
            _, mu, _ = net.encode(x)
            projected = torch.cat((c.projected[:i], net.fc21(mu), c.projected[i+1:]))
            # Recompute the entire decoder cohort: its BN statistics depend on x.
            decoded = net.decode(projected)
            full_x = torch.cat((c.clean[:i], x, c.clean[i+1:]))
            xi = net.xi_bn(full_x.mul(full_x.mul(decoded)))
            # Classifier eval uses fixed running stats, so other rows can be omitted.
            logits = net.classifier(xi[i:i+1]).index_select(1, c.system.output_order)
            results.append(logits)
            c.forwards += 1
        return torch.cat(results)


@dataclass
class _Entry:
    x: torch.Tensor
    logits: torch.Tensor
    gradient_mode: bool
    leaf: torch.Tensor | None = None
    graph: torch.Tensor | None = None
    weights: torch.Tensor | None = None
    gradient: torch.Tensor | None = None


class _CachedVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, owner, entry):
        ctx.owner, ctx.entry = owner, entry
        return entry.logits.clone()

    @staticmethod
    def backward(ctx, weights):
        if torch.is_grad_enabled():
            raise ValueError('Deterministic VJP cache supports first-order attacks only')
        owner, entry = ctx.owner, ctx.entry
        owner.check()
        if entry.weights is not None and torch.equal(weights, entry.weights):
            owner.vjp_hits += 1
            return entry.gradient.clone(), None, None
        if entry.graph is None:
            with torch.enable_grad():
                entry.leaf = entry.x.detach().requires_grad_()
                entry.graph = owner.function(entry.leaf)
            owner.network_forwards += 1
            torch.testing.assert_close(entry.graph.detach(), entry.logits, rtol=2e-5, atol=2e-6)
        gradient = torch.autograd.grad(entry.graph, entry.leaf, grad_outputs=weights)[0]
        if not torch.isfinite(gradient).all():
            raise FloatingPointError('Non-finite deterministic VJP')
        entry.weights, entry.gradient = weights.detach().clone(), gradient.detach().clone()
        entry.graph = entry.leaf = None
        owner.network_backwards += 1
        return gradient, None, None


class DeterministicVJPCache(nn.Module):
    """Reuse f(x) and J_f(x)^T v only when x and v are exactly unchanged.

    The caller must provide a guard for the frozen deterministic source graph.
    No gradients of another x/loss are substituted, and no EOT settings change.
    """
    def __init__(self, function, guard):
        super().__init__()
        self.function, self.guard = function, guard
        self.entry = None
        self.network_forwards = self.network_backwards = self.forward_hits = self.vjp_hits = 0

    def check(self):
        self.guard()

    def forward(self, x):
        self.check()
        if x.dtype != torch.float32 or torch.is_autocast_enabled(x.device.type):
            raise ValueError('Validated cache protocol uses FP32 without autocast')
        entry = self.entry
        needs_gradient = torch.is_grad_enabled() and x.requires_grad
        # CUDA may select different arithmetic kernels for input-gradient and
        # inference forwards. Never substitute logits across these two modes.
        hit = (entry is not None and needs_gradient == entry.gradient_mode
               and x.shape == entry.x.shape and x.device == entry.x.device
               and x.dtype == entry.x.dtype and torch.equal(x.detach(), entry.x))
        if hit:
            self.forward_hits += 1
        else:
            with torch.set_grad_enabled(torch.is_grad_enabled() and x.requires_grad):
                leaf = x.detach().requires_grad_(torch.is_grad_enabled() and x.requires_grad)
                output = self.function(leaf)
            if not torch.isfinite(output).all():
                raise FloatingPointError('Non-finite cached prediction logits')
            graph = output if output.requires_grad else None
            entry = _Entry(x.detach().clone(), output.detach().clone(), needs_gradient,
                           leaf if graph is not None else None, graph)
            self.entry = entry
            self.network_forwards += 1
        if torch.is_grad_enabled() and x.requires_grad:
            return _CachedVJP.apply(x, self, entry)
        return entry.logits.clone()

    def statistics(self):
        return {'network_forwards': self.network_forwards, 'network_backwards': self.network_backwards,
                'identical_input_forward_hits': self.forward_hits, 'identical_input_and_vjp_hits': self.vjp_hits,
                'scope': 'frozen deterministic eval only; logical AA/EOT budgets unchanged'}
