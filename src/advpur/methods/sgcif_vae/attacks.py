"""Attacks that respect the released model's batch-dependent inference."""
from __future__ import annotations

import torch
from torch import nn
import time

from ...common.attacks.pgd import loss_vector, mean_logits, project


def joint_pgd(model, x, labels, cfg):
    """Keep coherent complete-batch iterates, never splice per-image best rows.

    A batch is selected by number of observed errors, then mean attack loss.
    This is an empirical joint-batch attack, not independent-example optimization.
    """
    epsilon, step = float(cfg['epsilon']), float(cfg['step_size'])
    steps, eot, restarts = (int(cfg[k]) for k in ('steps', 'eot', 'restarts'))
    if cfg['norm'] != 'linf' or epsilon < 0 or step <= 0 or steps < 0 or min(eot, restarts) < 1:
        raise ValueError('Invalid joint-batch Linf PGD parameters')
    x = x.detach()
    best, best_score = x.clone(), (-1, -float('inf'))
    # Include clean cohort so random starts cannot erase a stronger clean failure count.
    candidates = [x]
    for restart in range(restarts):
        delta = torch.empty_like(x).uniform_(-epsilon, epsilon) if cfg.get('random_start', True) else torch.zeros_like(x)
        candidate = (x + delta).clamp(0, 1).detach()
        for iteration in range(steps+1):
            leaf = candidate.detach().requires_grad_(iteration < steps)
            gradient, logits_sum, losses = torch.zeros_like(x), None, []
            for _ in range(eot):
                with torch.set_grad_enabled(iteration < steps):
                    logits = model(leaf)
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError('Non-finite joint-batch prediction logits')
                    loss = loss_vector(logits, labels, cfg.get('loss', 'ce'))
                    if iteration < steps:
                        gradient += torch.autograd.grad(loss.sum(), leaf)[0].detach()/eot
                logits_sum = logits.detach()/eot if logits_sum is None else logits_sum+logits.detach()/eot
                losses.append(loss.detach().mean())
            if not torch.isfinite(gradient).all() or not all(torch.isfinite(value) for value in losses):
                raise FloatingPointError('Non-finite joint-batch PGD gradient/loss')
            score = (int(logits_sum.argmax(1).ne(labels).sum()), float(torch.stack(losses).mean()))
            if score > best_score:
                best, best_score = candidate.clone(), score
            if iteration < steps:
                candidate = (x + project(candidate+step*gradient.sign()-x, epsilon, 'linf')).clamp(0, 1).detach()
    with torch.no_grad():
        clean_logits = mean_logits(model, x, eot)
        clean_score = (int(clean_logits.argmax(1).ne(labels).sum()), float(loss_vector(clean_logits, labels, cfg.get('loss', 'ce')).mean()))
        if clean_score > best_score:
            best = candidates[0].clone()
    if (not torch.isfinite(best).all() or best.min() < 0 or best.max() > 1 or
            (best-x).abs().max() > epsilon+2e-6):
        raise AssertionError('Joint-batch PGD violated input range or threat budget')
    return best.detach()


class FixedCompanions(nn.Module):
    """A single target row varies; all clean companions and their order stay fixed."""
    def __init__(self, model, cohort, index):
        super().__init__()
        self.model, self.cohort, self.index = model, cohort.detach(), index

    def forward(self, candidates):
        # Official AA can change its candidate sub-batch. Evaluate each candidate
        # in its own original cohort, not by adding candidates as companions.
        outputs = []
        i = self.index
        for candidate in candidates:
            full = torch.cat((self.cohort[:i], candidate[None], self.cohort[i+1:]))
            logits = self.model(full)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Non-finite full-cohort source logits')
            outputs.append(logits[i:i+1])
        return torch.cat(outputs)


def fixed_cohort_logits(model, clean, candidates, repeats=1):
    return torch.cat([mean_logits(FixedCompanions(model, clean, i), candidates[i:i+1], repeats)
                      for i in range(len(clean))])


def fixed_cohort_purify(system, clean, candidates, count):
    with torch.no_grad():
        values = []
        for i in range(count):
            full = torch.cat((clean[:i], candidates[i:i+1], clean[i+1:]))
            values.append(system.purify(full)[i:i+1])
        return torch.cat(values)


def fixed_cohort_autoattack(model, x, labels, cfg, *, profile, seed, log_path,
                            optimization=None, journal_dir=None, journal_signature=None, progress=None,
                            checkpoint_sha256=None, manifest_sha256=None):
    from ...common.attacks.autoattack import autoattack
    from .aa_journal import AAJournal
    from .attack_cache import EncodedCohort, DeterministicVJPCache, _frozen_eval, _versions, verify_optimization
    optimization = optimization or {}
    system = getattr(model, 'system', model)
    verify_optimization(optimization,system,x,profile,checkpoint_sha256,manifest_sha256)
    journal = AAJournal(journal_dir, journal_signature, len(x)) if journal_dir is not None else None
    values, prepared, resumed_seconds, resumed_rows, statistics = [], None, 0., 0, {}
    for i in range(len(x)):
        saved = journal.load(i, x[i:i+1], labels[i], cfg['epsilon']) if journal else None
        if saved:
            values.append(saved['adversarial'])
            resumed_seconds += saved['seconds']
            resumed_rows += 1
            description = saved['description']
            for key, number in description.get('cache_statistics', {}).items():
                if isinstance(number, int):
                    statistics[key] = statistics.get(key, 0)+number
            if progress:
                progress(i+1, len(x), True)
            continue
        started = time.perf_counter()
        if optimization.get('encoded_companions', False) and len(x) > 1:
            if prepared is None:
                prepared = EncodedCohort(system, x)
            view = prepared.target(i)
        else:
            view = FixedCompanions(model, x, i)
        if optimization.get('deterministic_vjp', False):
            from .model import SGCIFVAE
            if not isinstance(system, SGCIFVAE):
                raise TypeError('Deterministic EOT cache is validated only for the pinned frozen SGCIF-VAE eval graph')
            _frozen_eval(system)
            version = _versions(system)
            def guard():
                _frozen_eval(system)
                if version != _versions(system):
                    raise ValueError('Source model changed during deterministic attack')
            view = DeterministicVJPCache(view, guard)
        path = log_path.with_name(log_path.stem+f'__row{i:03d}'+log_path.suffix)
        adv, description = autoattack(view, x[i:i+1], labels[i:i+1], cfg,
                                      profile=profile, seed=seed+i*100003, log_path=path)
        description['evaluation_optimization'] = {
            'encoded_companions': bool(prepared is not None),
            'deterministic_vjp': bool(optimization.get('deterministic_vjp', False)),
            'full_decoder_and_xi_bn_cohort_preserved': True,
            'final_predictions': 're-evaluated by the unmodified source full cohort'}
        if isinstance(view, DeterministicVJPCache):
            description['cache_statistics'] = view.statistics()
            for key, number in view.statistics().items():
                if isinstance(number, int):
                    statistics[key] = statistics.get(key, 0)+number
        seconds = time.perf_counter()-started
        if journal:
            journal.save(i, adv, labels[i], seconds, description)
        values.append(adv)
        if progress:
            progress(i+1, len(x), False)
    description.update(batch_semantics='individual_fixed_clean_companions', cohort_size=len(x),
                       final_decision='Each row re-evaluated separately with its original clean companions; stacked candidates are not a joint adversarial batch',
                       resumed_rows=resumed_rows, resumed_attack_seconds=resumed_seconds,
                       cache_statistics=statistics,
                       cost_note='Original complete-cohort final decisions; optional validated independent-branch/deterministic EOT caches only')
    return torch.cat(values), description
