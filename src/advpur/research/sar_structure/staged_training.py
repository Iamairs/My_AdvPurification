"""Audited training and resumable fixed-step screening of staged SAR restoration."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import time
from pathlib import Path

import torch
import yaml

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import ROOT, resolve_path
from ...common.data import PairedDataset, dataset_fingerprint, make_dataset
from .staged_restoration import (ConditionalUNet, MeanCorrectionHead, conditions,
    cosine_alpha_bar, decompose, generate_context, masks, masked_noise_loss,
    masked_regression_loss, mixed_pairs)


VARIANTS = ('single', 'uncertain_then_certain', 'certain_then_uncertain',
            'magnitude', 'disconnected', 'regression')


def save_checkpoint(path, payload):
    temporary = Path(path).with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def source_identity():
    return {p: file_hash(ROOT / p) for p in (
        'src/advpur/research/sar_structure/staged_restoration.py',
        'src/advpur/research/sar_structure/staged_training.py',
        'src/advpur/research/sar_structure/staged_evaluation.py',
        'src/advpur/research/sar_structure/observation_constraints.py')}


def git_revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def load_pairs(config, split):
    cfg = config['staged_restoration']
    data = make_dataset(config, split, full=True)
    expected_count = {'train': 2334, 'val': 413}[split]
    if len(data) != expected_count:
        raise ValueError(f'Expected {expected_count} {split} images')
    root = resolve_path(cfg['pairs'])
    if file_hash(root / 'manifest.json') != cfg['pairs_manifest_sha256']:
        raise ValueError('Pair manifest SHA-256 differs')
    pairs = PairedDataset(data, root)
    attack = pairs.manifest['recipe']['attack']
    if (pairs.manifest.get('profile') != 'benchmark' or pairs.manifest.get('role') != 'adversarial'
            or attack['norm'] != 'linf' or attack['steps'] != 10
            or abs(attack['epsilon'] - cfg['epsilon']) > 1e-9):
        raise ValueError('Expected benchmark PGD10 8/255 pairs')
    return data, pairs


def tensor_pairs(pairs, device, epsilon, limit=None):
    records = [pairs[i] for i in range(len(pairs) if limit is None else min(limit, len(pairs)))]
    clean = torch.stack([r[0] for r in records]).to(device)
    observed = torch.stack([r[1] for r in records]).to(device)
    if (clean-observed).abs().max() > epsilon + 2e-6:
        raise ValueError('Pair exceeds the certified perturbation budget')
    return clean, observed


def seed_training(seed, device):
    # Do not initialize or change random states on other CUDA devices.
    torch.random.default_generator.manual_seed(seed)
    if device.type == 'cuda':
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def rng_state(device):
    return {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None}


def restore_rng(state, device):
    torch.set_rng_state(state['cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)


def validate_settings(config):
    cfg = config['staged_restoration']
    train = cfg['training']
    if abs(float(cfg['epsilon'])-8/255) > 1e-9:
        raise ValueError('First staged protocol fixes epsilon=8/255')
    if set(train['variants']) - set(VARIANTS) or len(set(train['variants'])) != len(train['variants']):
        raise ValueError('Unknown or duplicate training variants')
    if min(int(train[k]) for k in ('updates', 'batch_size', 'diffusion_steps', 'sampling_steps',
                                   'context_steps', 'locked_context_steps', 'save_every', 'log_every')) < 1:
        raise ValueError('Training step and batch settings must be positive')
    if not 0 <= float(train['ema_decay']) < 1 or not 0 <= float(train['zero_pair_fraction']) <= 1:
        raise ValueError('Invalid EMA or mixture fraction')
    if int(train['batch_size']) % 4 or float(train['zero_pair_fraction']) != .25:
        raise ValueError('Matched screening requires exact 75% attacked / 25% zero pairs')
    if (int(train['sampling_steps'])*2 > int(train['diffusion_steps']) or
            max(int(train['context_steps']), int(train['locked_context_steps'])) > int(train['diffusion_steps'])):
        raise ValueError('Sampling call budget exceeds the diffusion schedule')
    mean = cfg['mean_head']
    if int(mean['train_steps']) < 1 or int(mean['batch_size']) < 4 or int(mean['batch_size']) % 4:
        raise ValueError('Mean-head training requires positive steps and batches divisible by four')
    if cfg['evaluation']['split'] not in ('diagnostic', 'confirmation'):
        raise ValueError('Only locked validation partitions are supported by this entry point')
    if float(cfg['evaluation']['eta']) != 0:
        raise ValueError('Matched screening requires DDIM eta=0')


def training_loss(model, ema_model, clean, observed, head, cfg, variant, step):
    train, epsilon = cfg['training'], float(cfg['epsilon'])
    mu, details = decompose(observed)
    with torch.no_grad():
        mu_hat = mu + head(mu, details, epsilon)
        cond = conditions(observed, epsilon, mu_hat)
        first, second = masks(cond, variant)
    residual = (decompose(clean)[1]-details)/(2*epsilon)
    if residual.abs().max() > 1 + 5e-5:
        raise ValueError('Normalized residual lies outside the paired budget')
    alpha = cosine_alpha_bar(int(train['diffusion_steps']), clean.device)
    previous, context_calls = None, 0
    regression = variant == 'regression'
    # The 15-step context tail applies to the locked extension, not the initial 2k screening.
    locked = bool(train.get('locked_extension', False))
    context_steps = (int(train['locked_context_steps']) if locked and
        step > int(train['updates'])-int(train['lock_context_last_updates']) else int(train['context_steps']))
    if variant not in ('single', 'disconnected') and step > int(train['warmup_updates']):
        previous = generate_context(ema_model, cond, first, alpha, context_steps,
            regression=regression, clip_residual=bool(train.get('clip_residual', True)))
        if not torch.isfinite(previous).all() or previous.abs().max() > 1 + 1e-6:
            raise FloatingPointError('Generated stage context escaped the normalized residual range')
        context_calls = 1 if regression else context_steps
    terms, active_counts, stage_losses = [], [], []
    phases = (first,) if variant == 'single' else (first, second)
    for stage, responsible in enumerate(phases):
        context = previous if stage else None
        if regression:
            loss, _ = masked_regression_loss(model, residual, cond, responsible, stage, context)
        else:
            times = torch.randint(len(alpha), (len(clean),), device=clean.device)
            loss, _ = masked_noise_loss(model, residual, cond, responsible, times,
                torch.randn_like(residual), alpha, torch.full_like(times, stage), context)
        # Empty phases still produce a differentiable zero through the model output.
        active = int((responsible.flatten(1).sum(1) > 0).sum())
        if loss.numel():
            terms.append(loss.mean())
        stage_losses.append(float(loss.mean().detach()) if loss.numel() else None)
        active_counts.append(active)
    # A phase with no active coefficients in the whole minibatch contributes no
    # objective term; it must not silently halve the other phase's gradient.
    objective = torch.stack(terms).mean() if terms else next(model.parameters()).sum()*0
    return objective, {'stage_losses': stage_losses,
        'active_images': active_counts, 'context_calls': context_calls,
        'context_steps': context_steps if context_calls else 0,
        'max_generated_context': float(previous.abs().max()) if previous is not None else 0.}


def train_study(config, output_root, device, *, smoke=False, resume=False):
    validate_settings(config)
    cfg = copy.deepcopy(config['staged_restoration'])
    if smoke:
        cfg['mean_head'].update(train_steps=2, batch_size=8)
        cfg['training'].update(updates=3, warmup_updates=1, save_every=1, log_every=1,
                               context_steps=2)
    profile = 'smoke' if smoke else 'benchmark'
    root = resolve_path(output_root)
    if root.exists() and any(root.iterdir()) and not resume:
        raise FileExistsError('Output exists; use --resume or a new output directory')
    root.mkdir(parents=True, exist_ok=True)
    data, pairs = load_pairs(config, 'train')
    identity = {'format': 'staged_restoration_v1', 'profile': profile, 'seed': int(config['seed']),
        'settings': cfg, 'dataset': dataset_fingerprint(data), 'source': source_identity()}
    identity_hash = json_hash(identity)
    if (root/'identity.json').exists():
        if json.loads((root/'identity.json').read_text(encoding='utf-8')) != identity:
            raise ValueError('Resume identity differs (data, config, profile or source)')
    else:
        atomic_json(root/'identity.json', identity)
        (root/'config.resolved.yaml').write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
        atomic_json(root/'provenance.json', {'git_commit': git_revision(),
            'pair_manifest_sha256': file_hash(resolve_path(cfg['pairs'])/'manifest.json'),
            'device': str(device), 'torch': str(torch.__version__),
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None})
    clean_all, adv_all = tensor_pairs(pairs, device, cfg['epsilon'], limit=16 if smoke else None)
    mean_cfg, train = cfg['mean_head'], cfg['training']
    seed_training(int(config['seed']), device)
    head = MeanCorrectionHead(int(mean_cfg['hidden'])).to(device)
    mean_file = root/'mean_head.pt'
    if mean_file.exists():
        saved = torch.load(mean_file, map_location='cpu', weights_only=True)
        if saved['identity'] != identity_hash:
            raise ValueError('Shared mean head identity differs')
        head.load_state_dict(saved['state_dict'])
    else:
        optimizer = torch.optim.AdamW(head.parameters(), lr=float(mean_cfg['learning_rate']), weight_decay=0.)
        started = time.monotonic(); history = []
        for step in range(1, int(mean_cfg['train_steps'])+1):
            ids = torch.randint(len(clean_all), (int(mean_cfg['batch_size']),), device=device)
            clean, adversarial = clean_all[ids], adv_all[ids]
            observed, zero = mixed_pairs(clean, adversarial, .25)
            mu, details = decompose(observed)
            target = (decompose(clean)[0]-mu)/cfg['epsilon']
            predicted = head(mu, details, cfg['epsilon'])/cfg['epsilon']
            loss = (predicted-target).abs().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite mean-head objective')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            if step == 1 or step % 100 == 0 or step == int(mean_cfg['train_steps']):
                history.append({'step': step, 'l1': float(loss.detach()), 'zero_pairs': int(zero.sum())})
        save_checkpoint(mean_file, {'format': 'staged_mean_v1', 'identity': identity_hash,
            'state_dict': cpu_state(head), 'hidden': int(mean_cfg['hidden']), 'profile': profile})
        atomic_json(root/'mean_training.json', {'steps': int(mean_cfg['train_steps']),
            'seconds': time.monotonic()-started, 'history': history})
    head.eval().requires_grad_(False)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    records = []
    for variant in train['variants']:
        seed_training(int(config['seed']), device)
        model = ConditionalUNet(tuple(cfg['model']['channels']), int(cfg['model']['blocks_per_level'])).to(device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(train['learning_rate']),
                                    weight_decay=float(train['weight_decay']))
        folder = root/variant; folder.mkdir(exist_ok=True)
        path = folder/'last.pt'; start = 0; context_total = 0; elapsed_prior = 0.
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['identity'] != identity_hash or saved['mean_sha256'] != file_hash(mean_file):
                raise ValueError('Checkpoint identity differs')
            model.load_state_dict(saved['state_dict']); ema.load_state_dict(saved['ema_state_dict'])
            optimizer.load_state_dict(saved['optimizer']); restore_rng(saved['rng'], device)
            start, context_total, elapsed_prior = saved['step'], saved['context_calls'], saved['elapsed_seconds']
        started = time.monotonic()
        for step in range(start+1, int(train['updates'])+1):
            # Dedicated batch RNG makes all variants consume identical sample IDs and zero pairs.
            sample_rng = torch.Generator(device=device).manual_seed(int(config['seed'])+step*7919)
            ids = torch.randint(len(clean_all), (int(train['batch_size']),), device=device, generator=sample_rng)
            clean, adversarial = clean_all[ids], adv_all[ids]
            zero = torch.zeros(len(clean), dtype=torch.bool, device=device)
            zero[torch.randperm(len(clean), device=device, generator=sample_rng)[:len(clean)//4]] = True
            observed = torch.where(zero[:, None, None, None], clean, adversarial)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = training_loss(model, ema, clean, observed, head, cfg, variant, step)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite {variant} training objective at {step}')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float(train['grad_clip']), error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for p, source in zip(ema.parameters(), model.parameters()):
                    p.lerp_(source, 1-float(train['ema_decay']))
            context_total += parts['context_calls']
            row = {'step': step, 'loss': float(loss.detach()), 'grad_norm': float(grad),
                'zero_pairs': int(zero.sum()), 'context_total': context_total,
                'elapsed_seconds': elapsed_prior+time.monotonic()-started, **parts}
            if step == 1 or step % int(train['log_every']) == 0 or step == int(train['updates']):
                with (folder/'training.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row)+'\n')
                print(variant, step, row['loss'], flush=True)
            atomic_json(root/'heartbeat.json', {'variant': variant, **row})
            if step % int(train['save_every']) == 0 or step == int(train['updates']):
                save_checkpoint(path, {'format': 'staged_restoration_v1', 'variant': variant,
                    'identity': identity_hash, 'mean_sha256': file_hash(mean_file), 'profile': profile,
                    'step': step, 'state_dict': cpu_state(model), 'ema_state_dict': cpu_state(ema),
                    'optimizer': optimizer.state_dict(), 'rng': rng_state(device),
                    'context_calls': context_total, 'elapsed_seconds': row['elapsed_seconds']})
        metadata = {'variant': variant, 'steps': int(train['updates']), 'status': 'completed',
                    'checkpoint_sha256': file_hash(path), 'profile': profile,
                    'context_calls': context_total,
                    'training_seconds': elapsed_prior+time.monotonic()-started}
        atomic_json(folder/'training.json', metadata); records.append(metadata)
    report = {'status': 'smoke_completed' if smoke else 'training_completed', 'profile': profile,
              'identity_sha256': identity_hash, 'mean_sha256': file_hash(mean_file), 'variants': records,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
    atomic_json(root/'study.json', report)
    return report
