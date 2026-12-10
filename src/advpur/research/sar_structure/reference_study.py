"""Run the predeclared A0–A3 fixed clean-reference experiment."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import ROOT, load_config, resolve_path
from ...common.data import dataset_fingerprint
from .clean_reference import (
    cached_references, endpoint, local_loss, local_targets, make_corrected, reconstruction_loss,
    references, roi_bounds,
)
from .paired_study import batch, cached_hash, classifier, load_pairs, make_base, parameter_digest, read, save_tensor
from .reference_evaluation import GROUPS, comparisons, evaluate, review

DEFAULT_CONFIG = 'configs/experiments/research/sar_structure/mstar_fixed_clean_reference.yaml'


@contextmanager
def run_lock(path):
    with path.open('a+b') as stream:
        if not stream.tell():
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def validation_indices(data, settings):
    archived = read(resolve_path(settings['validation_split']))['indices']
    if set(archived) != {'diagnostic', 'confirmation'}:
        raise ValueError('Unexpected validation split names')
    indices, ids = {}, {}
    roster = [record['output'] for record in data.records]
    expected = read(resolve_path(settings['validation_split']))
    from .paired_study import split_validation
    if archived != split_validation(data):
        raise ValueError('Current dataset order does not match the archived validation split')
    recorded_ids = expected.get('ids', {})
    for name, count in (('diagnostic', 202), ('confirmation', 211)):
        subset = archived[name]
        indices[name] = subset
        ids[name] = [roster[i] for i in subset]
        if len(subset) != count or (name in recorded_ids and ids[name] != recorded_ids[name]):
            raise ValueError(f'Unexpected {name} validation sample IDs')
    flat = indices['diagnostic'] + indices['confirmation']
    if sorted(flat) != list(range(len(data))) or len(set(roster)) != len(roster):
        raise ValueError('Validation must cover the complete disjoint cohort')
    return indices, ids


def frozen_identity(config, base_info, data, pairs):
    parent = root_revision()
    source_dir = Path(__file__).parent
    filenames = [source_dir / name for name in ('clean_reference.py', 'reference_study.py',
                                                 'reference_evaluation.py', 'paired_trajectory.py', 'paired_study.py')]
    filenames.extend(ROOT / name for name in ('src/advpur/methods/diffpure/sde.py',
                      'src/advpur/common/models/image_io.py', 'third_party/diffpure/runners/diffpure_sde.py'))
    return {'commit': parent, 'source': {str(p.relative_to(ROOT).as_posix()): cached_hash(p) for p in filenames},
            'base': base_info, 'preprocessing': config['dataset'], 'sampler': config['purification'],
            'torch': str(torch.__version__), 'train': dataset_fingerprint(data),
            'pair_manifest': cached_hash(pairs.root / 'manifest.json')}


def root_revision():
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def save_fixed_json(path, value):
    if path.exists() and json_hash(read(path)) != json_hash(value):
        raise ValueError(f'Locked artifact differs, use a new run root: {path.name}')
    atomic_json(path, value)


def preflight(root, config, base, data, pairs, val, val_pairs, device):
    settings = config['research_clean_reference']
    indices, ids = validation_indices(val, settings)
    save_fixed_json(root / 'split.json', {'indices': indices, 'ids': ids, 'dataset': dataset_fingerprint(val),
                                         'archive_sha256': file_hash(resolve_path(settings['validation_split']))})
    audit_path = root / 'preflight.json'
    if audit_path.exists():
        audit = read(audit_path)
        if file_hash(root / 'target_roi_preview.png') != audit['roi_preview_sha256']:
            raise ValueError('Target ROI preview changed')
        return
    selected = [next(i for i in indices['diagnostic'] if val.records[i]['class'] == name) for name in val.classes]
    clean, attacked, _, sids = batch(val_pairs, selected, device)
    bounds = roi_bounds(clean.shape, settings['roi_size'], settings.get('roi_offset'))
    clf, _ = classifier(config, val, device)
    zero, _ = make_corrected(base, settings)
    with torch.no_grad():
        ref = references(base, clean, attacked, settings['interval'], settings['seeds'][0])
        t = ref.drive
        c = base(clean, noise=t.noise, brownian_entropy=t.seed)
        a = base(attacked, noise=t.noise, brownian_entropy=t.seed)
        z = zero(clean, noise=t.noise, brownian_entropy=t.seed)
        errors = [float((left - right).abs().max()) for left, right in zip((c, a, c), (*ref.targets, z))]
        equal = all(torch.equal(clf(left).argmax(1), clf(right).argmax(1))
                    for left, right in zip((c, a, c), (*ref.targets, z)))
        same = references(base, clean, clean, settings['interval'], t.seed)
        identity = torch.equal(*same.targets)
    if max(errors) > 1e-5 or not equal or not identity:
        raise ValueError(f'Original, replay and zero correction failed equivalence check: {errors}')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    preview = [next(i for i, row in enumerate(data.records) if row['class'] == name) for name in data.classes]
    preview_images, _, _, preview_ids = batch(pairs, preview, torch.device('cpu'))
    figure, axes = plt.subplots(math.ceil(len(preview) / 5), 5, figsize=(11, 4), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, image, sid in zip(axes.flat, preview_images, preview_ids):
        y0, y1, x0, x1 = bounds
        ax.imshow(image[0], cmap='gray', vmin=0, vmax=1)
        ax.add_patch(Rectangle((x0-.5, y0-.5), x1-x0, y1-y0, fill=False, edgecolor='lime'))
        ax.set_title(sid.split('/')[1], fontsize=8)
    figure.tight_layout()
    figure.savefig(root / 'target_roi_preview.png', dpi=150)
    plt.close(figure)
    atomic_json(audit_path, {'max_error_clean_adv_zero': errors, 'predictions_equal': equal,
                             'identical_inputs_equal': identity, 'roi_yxyx': bounds,
                             'sample_ids': sids, 'preview_ids': preview_ids,
                             'roi_preview_sha256': file_hash(root / 'target_roi_preview.png')})


def loss_forward(group, purifier, items, reference, settings):
    clean = items[0]
    outputs = tuple(endpoint(purifier, state, reference.drive, reference.start, clean.shape, training=True)
                    for state in reference.prefixes)
    loss = reconstruction_loss(outputs, clean if group == 'a1' else reference.targets[0])
    if group != 'a3':
        return loss, None, []
    targets = local_targets(clean, reference.targets[0], settings)
    coverage = [{'sample_id': sid, 'label': int(label), 'contrast': c, 'edge': g}
                for sid, label, c, g in zip(items[3], items[2], *targets[2])]
    return loss, local_loss(outputs, targets, settings['huber_beta']), coverage


def component_norm(loss, parameters):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return float(torch.stack([grad.square().sum() for grad in gradients if grad is not None]).sum().sqrt())


def calibrate_lambda(folder, batches, forward, branch, settings, identity):
    path = folder / 'local_weight.json'
    if path.exists():
        stored = read(path)
        if stored['identity'] != identity or not math.isfinite(stored['weight']) or stored['weight'] <= 0:
            raise ValueError('Local-loss calibration no longer matches the run')
        return stored['weight']
    log, ratios = [], []
    for step, indices in enumerate(batches[:settings['calibration_batches']], 1):
        whole, local, coverage = forward(indices, step)
        a, b = (component_norm(loss, tuple(branch.parameters())) for loss in (whole, local))
        log.append({'step': step, 'reference_gradient': a, 'local_gradient': b, 'coverage': coverage})
        if np.isfinite(a) and np.isfinite(b) and min(a, b) > 0:
            ratios.append(a / b)
    if not ratios:
        raise ValueError('No valid local-gradient calibration batch; inspect clean ROI and retained points')
    weight = settings['local_gradient_share'] * float(np.median(ratios))
    atomic_json(path, {'identity': identity, 'weight': weight, 'batches': log})
    return weight


def train_control(config, root, group, base, data, pairs, identity, device, smoke=False):
    settings = config['research_clean_reference']
    steps = settings['smoke_steps'] if smoke else settings['max_steps']
    folder = root / ('smoke' if smoke else 'training') / group
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / 'metadata.json'
    checkpoint = folder / 'last.pt'
    bound = json_hash({'run': identity, 'group': group, 'steps': steps, 'smoke': smoke})
    torch.manual_seed(settings['training_seed'])
    purifier, branch = make_corrected(base, settings)
    optimizer = torch.optim.AdamW(branch.parameters(), lr=settings['learning_rate'], weight_decay=0.)
    order = np.random.default_rng(settings['training_seed']).permutation(len(data)).tolist()
    size = settings['batch_size']
    batches = [order[i:i + size] for i in range(0, len(order), size)]

    def forward(indices, step):
        items = batch(pairs, indices, device)
        ref = cached_references(root / 'reference_cache', {'run': identity, 'ids': items[3], 'step': step},
                                base, *items[:2], settings['interval'], settings['training_seed'] + step * 100003)
        return loss_forward(group, purifier, items, ref, settings)

    weight = calibrate_lambda(folder, batches, forward, branch, settings, bound) if group == 'a3' else 0.
    previous = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved['identity'] != bound or saved['weight'] != weight or not 0 <= saved['step'] <= steps:
            raise ValueError(f'{group} checkpoint no longer matches the experiment')
        branch.load_state_dict(saved['branch'])
        optimizer.load_state_dict(saved['optimizer'])
        previous = saved['step']
    log = folder / 'training.jsonl'
    text = log.read_text(encoding='utf-8') if log.exists() else ''
    complete_lines = text.splitlines() if text.endswith('\n') else text.splitlines()[:-1]
    entries = [json.loads(line) for line in complete_lines]
    entries = [row for row in entries if row['step'] <= previous]
    if [row['step'] for row in entries] != list(range(1, previous + 1)):
        raise ValueError(f'{group} training log has missing or duplicate committed steps')
    if len(entries) == steps and meta_path.exists():
        metadata = read(meta_path)
        if (metadata['identity'] != bound or metadata['checkpoint_sha256'] != file_hash(checkpoint)
                or metadata['log_sha256'] != file_hash(log)):
            raise ValueError(f'{group} completed training integrity check failed')
        return metadata
    with log.open('w', encoding='utf-8') as stream:
        for row in entries:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    base_before = parameter_digest(base.model)
    start = time.monotonic()
    milestones = set(settings['save_at']) | {steps}
    with log.open('a', encoding='utf-8') as stream:
        for step in range(previous + 1, steps + 1):
            optimizer.zero_grad(set_to_none=True)
            whole, local, coverage = forward(batches[(step - 1) % len(batches)], step)
            loss = whole if local is None else whole + weight * local
            if not torch.isfinite(loss):
                raise FloatingPointError(f'{group} has non-finite objective at step {step}')
            row = {'step': step, 'mse': float(whole.detach()), 'local': float(local.detach()) if local is not None else None,
                   'coverage': coverage, 'loss': float(loss.detach())}
            if local is not None and (step == 1 or step % 100 == 0):
                parameters = tuple(branch.parameters())
                row.update(reference_gradient=component_norm(whole, parameters),
                           weighted_local_gradient=weight * component_norm(local, parameters))
            loss.backward()
            if any(p.grad is not None for p in base.model.parameters()):
                raise RuntimeError('The frozen bridge received parameter gradients')
            row['gradient'] = float(torch.nn.utils.clip_grad_norm_(branch.parameters(), 1., error_if_nonfinite=True))
            optimizer.step()
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            if step % settings['save_every'] == 0 or step in milestones:
                stream.flush()
                os.fsync(stream.fileno())
                payload = {'identity': bound, 'step': step, 'weight': weight,
                           'branch': branch.state_dict(), 'optimizer': optimizer.state_dict()}
                save_tensor(checkpoint, payload)
                if step in milestones and step != steps:
                    save_tensor(folder / f'checkpoint_{step}.pt', payload)
                print(f'{group} {"smoke" if smoke else "train"} {step}/{steps}', flush=True)
    if parameter_digest(base.model) != base_before:
        raise RuntimeError('Frozen bridge changed')
    reloaded = torch.load(checkpoint, map_location=device, weights_only=True)
    if not all(torch.equal(value, reloaded['branch'][key]) for key, value in branch.state_dict().items()):
        raise ValueError('Correction checkpoint roundtrip failed')
    if group == 'a3':
        coverage = {}
        for line in log.read_text(encoding='utf-8').splitlines():
            for item in json.loads(line)['coverage']:
                for family in ('contrast', 'edge'):
                    key = str(item['label'])
                    group_totals = coverage.setdefault(key, {}).setdefault(
                        family, {'images': 0, 'empty': 0, 'candidates': 0, 'retained': 0})
                    points = item[family]
                    group_totals['images'] += 1
                    group_totals['empty'] += int(points['kept'] == 0)
                    group_totals['candidates'] += points['candidates']
                    group_totals['retained'] += points['kept']
        atomic_json(folder / 'local_coverage_by_class.json', coverage)
    report = {'identity': bound, 'group': group, 'steps': steps, 'smoke': smoke, 'weight': weight,
              'checkpoint_sha256': file_hash(checkpoint), 'log_sha256': file_hash(log), 'base_digest': base_before,
              'seconds_this_invocation': time.monotonic() - start}
    if smoke:
        items = batch(pairs, batches[0], device)
        with torch.no_grad():
            ref = references(base, *items[:2], settings['interval'], settings['training_seed'])
            outputs = [endpoint(purifier, state, ref.drive, ref.start, items[0].shape) for state in ref.prefixes]
        save_tensor(folder / 'sample.pt', {'ids': items[3], 'input': items[0].cpu(),
                    'clean_reference': ref.targets[0].cpu(), 'clean_output': outputs[0].cpu(),
                    'attack_reference': ref.targets[1].cpu(), 'attack_output': outputs[1].cpu()})
    atomic_json(meta_path, report)
    return report



def load_controls(config, base, root, identity, device, strengths=()):
    models, checkpoints = {'a0': (base, None)}, {}
    settings = config['research_clean_reference']
    for group in (*GROUPS[1:], *strengths):
        source = 'a1' if isinstance(group, float) else group
        directory = root / 'training' / source
        path = directory / 'last.pt'
        digest = file_hash(path)
        meta = read(directory / 'metadata.json')
        saved = torch.load(path, map_location=device, weights_only=True)
        expected = json_hash({'run': identity, 'group': source, 'steps': settings['max_steps'], 'smoke': False})
        if (saved['step'] != settings['max_steps'] or saved['identity'] != expected
                or meta['identity'] != expected or meta['checkpoint_sha256'] != digest):
            raise ValueError(f'{source} training is incomplete or checkpoint identity differs')
        purifier, branch = make_corrected(base, settings)
        branch.load_state_dict(saved['branch'], strict=True)
        purifier.eval().requires_grad_(False)
        name = group if isinstance(group, str) else f'a1_strength_{group:g}'
        if isinstance(group, float):
            branch.strength = group
        models[name], checkpoints[name] = (purifier, branch), digest
    return models, checkpoints


def strength_distances(reports, candidate, control):
    distances = []
    for groups in reports.values():
        for case in ('clean', 'pgd'):
            target = groups[candidate]['metrics'][case]['rms_change_median']
            actual = groups[control]['metrics'][case]['rms_change_median']
            distances.append(abs(actual - target) / max(target, 1e-8))
    return distances


def match_strength(reports, strengths, tolerance):
    matches = {}
    for candidate in ('a2', 'a3'):
        values = {}
        for strength in strengths:
            name = 'a1' if strength == 1. else f'a1_strength_{strength:g}'
            distances = strength_distances(reports, candidate, name)
            values[name] = {'maximum_relative_difference': max(distances),
                            'mean_relative_difference': float(np.mean(distances))}
        best = min(values, key=lambda tag: values[tag]['maximum_relative_difference'])
        matches[candidate] = {'nearest': best, 'matched': best if values[best]['maximum_relative_difference'] <= tolerance else None,
                              'diagnostic_distances': values}
    return matches


def report_stage(root, part, reports, seeds, settings, matched=None):
    pairs = [(group, 'a0') for group in GROUPS[1:]] + [('a2', 'a1'), ('a3', 'a2')]
    if matched:
        pairs.extend((candidate, entry['matched']) for candidate, entry in matched.items()
                     if entry['matched'] not in (None, 'a1'))
    cases = ('clean', 'pgd', 'aa') if part == 'test' else ('clean', 'pgd')
    stats = comparisons(reports, pairs, cases, seeds, settings['bootstrap_repetitions'])
    directory = root / 'evaluation' / part
    atomic_json(directory / 'paired_comparisons.json', stats)
    results = {str(seed): {group: values['metrics'] for group, values in reports[seed].items()} for seed in seeds}
    atomic_json(directory / 'summary.json', results)
    lines = [f'# 固定干净参照实验 {part}', '', '每个种子为一次随机预测，所有结果来自固定输入。',
             '', '| 组别 | 种子 | 干净认对 | PGD 认对 | AA 认对 | 全部认对 | PGD Sobel |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for seed in seeds:
        for group, values in reports[seed].items():
            m = values['metrics']
            n = m['count']
            aa = f'{m["aa"]["correct"]}/{n}' if 'aa' in m else '—'
            sobel = m['pgd']['sobel']['mean']
            direction = f'{sobel:.4f}' if sobel is not None else '—'
            lines.append(f'| {group} | {seed} | {m["clean"]["correct"]}/{n} | {m["pgd"]["correct"]}/{n} | '
                         f'{aa} | {m["joint_correct"]}/{n} | {direction} |')
    if matched:
        lines.extend(('', '强度对照由诊断集锁定。逐图数据与强度匹配记录随实验归档。'))
    (directory / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    plot_outputs(directory, reports[seeds[0]], seeds[0])


def plot_outputs(directory, reports, seed):
    from matplotlib import pyplot as plt
    folder = directory / str(seed)
    example = torch.load(folder / 'examples.pt', map_location='cpu', weights_only=True)
    names = [key for key in ('input_clean', *(f'{g}_clean' for g in GROUPS), 'input_pgd',
                              *(f'{g}_pgd' for g in GROUPS)) if key in example]
    figure, axes = plt.subplots(len(example['ids']), len(names), squeeze=False,
                               figsize=(1.7 * len(names), 1.7 * len(example['ids'])))
    for i, sid in enumerate(example['ids']):
        for j, name in enumerate(names):
            ax = axes[i, j]
            ax.imshow(example[name][i, 0], cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
            if i == 0:
                ax.set_title(name, fontsize=8)
            if j == 0:
                ax.text(.02, .02, sid.split('/')[-1], transform=ax.transAxes, color='white', fontsize=7)
    figure.tight_layout()
    figure.savefig(directory / 'fixed_examples.png', dpi=150)
    plt.close(figure)
    contrasts = [(g, case) for case in ('clean', 'pgd') for g in GROUPS[1:]]
    figure, axes = plt.subplots(len(example['ids']), len(contrasts), squeeze=False,
                               figsize=(2 * len(contrasts), 1.9 * len(example['ids'])))
    for i in range(len(example['ids'])):
        for j, (group, case) in enumerate(contrasts):
            change = example[f'{group}_{case}'][i, 0] - example[f'a0_{case}'][i, 0]
            ax = axes[i, j]
            panel = ax.imshow(change, cmap='coolwarm', vmin=-.08, vmax=.08)
            ax.axis('off')
            if i == 0:
                ax.set_title(f'{group}/{case} - a0', fontsize=8)
    figure.colorbar(panel, ax=axes.ravel().tolist(), label='image-scale change', shrink=.65)
    figure.savefig(directory / 'difference_from_a0.png', dpi=150)
    plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(11, 3))
    for group in GROUPS[1:]:
        rows = reports[group]['telemetry']['pgd']
        for ax, key in zip(axes, ('mean_relative_rms', 'cap_fraction', 'mean_image_rms')):
            ax.plot([row['t'] for row in rows], [row[key] for row in rows], label=group)
            ax.set_title(key)
            ax.set_xlabel('forward noise timestep')
    for ax in axes:
        ax.invert_xaxis()
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(directory / 'correction_steps.png', dpi=150)
    plt.close(figure)


def run_evaluation(config, root, device, base, identity, indices, part):
    settings = config['research_clean_reference']
    seeds = settings['seeds']
    strengths, matches = (), None
    if part == 'confirmation':
        diagnostic = read(root / 'diagnostic_decision.json')
        if diagnostic['selected'] is None:
            print('Diagnostic gate did not pass; confirmation is skipped.', flush=True)
            return False
        matches = diagnostic['matches']
        strengths = tuple(sorted({float(v['matched'].rsplit('_', 1)[-1])
                                  for v in matches.values() if v['matched'] not in (None, 'a1')}))
    elif part == 'test':
        lock_path = root / 'test_lock.json'
        if not lock_path.exists():
            raise ValueError('Formal test requires a candidate that passed diagnostic and confirmation')
        locked = read(lock_path)
        if locked['run'] != identity or locked['selected'] is None:
            raise ValueError('No confirmed, locked candidate for test')
    models, hashes = load_controls(config, base, root, identity, device, strengths)
    if part == 'test' and hashes != locked['checkpoints']:
        raise ValueError('Test checkpoint changed after the confirmation gate')
    if part == 'confirmation' and {g: hashes[g] for g in GROUPS[1:]} != diagnostic['checkpoints']:
        raise ValueError('Confirmation checkpoints differ from diagnosis')
    reports = {seed: evaluate(config, root, device, base, models, {'run': identity, 'checkpoints': hashes},
                              part, seed, indices.get(part)) for seed in seeds}
    if part == 'diagnostic':
        tolerance = settings['strength_match_tolerance']
        needs_sweep = any(
            values[group]['metrics'][case]['rms_change_median']
            < (1 - tolerance) * values['a1']['metrics'][case]['rms_change_median']
            for values in reports.values() for case in ('clean', 'pgd') for group in ('a2', 'a3')
        )
        strengths = tuple(float(s) for s in settings['strength_grid'] if s != 1.) if needs_sweep else ()
        if strengths:
            additional, additional_hashes = load_controls(config, base, root, identity, device, strengths)
            variants = {name: model for name, model in additional.items() if name.startswith('a1_strength_')}
            for seed in seeds:
                reports[seed].update(evaluate(config, root, device, base, variants,
                                              {'run': identity, 'checkpoints': additional_hashes},
                                              'diagnostic_strength', seed, indices['diagnostic'], list(strengths)))
        matches = match_strength(reports, (*strengths, 1.), tolerance)
    if part == 'confirmation':
        confirmation_matches = {}
        for group, entry in matches.items():
            name = entry['matched']
            if name is not None:
                distances = strength_distances(reports, group, name)
                confirmation_matches[group] = {'name': name, 'per_seed_and_input': distances,
                                               'still_matched': max(distances) <= settings['strength_match_tolerance']}
        a2_match = confirmation_matches.get('a2')
        if a2_match and a2_match['still_matched']:
            comparison_rows = []
            for seed, groups in reports.items():
                fixed = groups['a2']['metrics']
                control = groups[a2_match['name']]['metrics']
                comparison_rows.append({
                    'seed': seed,
                    'attack_reference_rms_delta': fixed['attack_ref_rms']['mean'] - control['attack_ref_rms']['mean'],
                    'clean_reference_rms_delta': fixed['same_drive_clean_ref_rms']['mean'] - control['same_drive_clean_ref_rms']['mean'],
                })
            a2_match['reference_distance_deltas'] = comparison_rows
            a2_match['supports_fixed_reference'] = all(row['attack_reference_rms_delta'] < 0
                and row['clean_reference_rms_delta'] <= 0 for row in comparison_rows)
        atomic_json(root / 'evaluation' / part / 'strength_match_check.json', confirmation_matches)
    report_stage(root, part, reports, seeds, settings, matches)
    if part == 'test':
        return True
    decision = review(reports, seeds, settings['clean_tolerance'])
    checkpoints = {group: hashes[group] for group in GROUPS[1:]}
    if part == 'diagnostic':
        save_fixed_json(root / 'diagnostic_decision.json',
                        {**decision, 'matches': matches, 'checkpoints': checkpoints})
        return decision['selected'] is not None
    selected = diagnostic['selected']
    passed = decision['groups'][selected]['passes']
    save_fixed_json(root / 'confirmation_decision.json', {**decision, 'locked_candidate': selected, 'passed': passed})
    if passed:
        save_fixed_json(root / 'test_lock.json', {'run': identity, 'selected': selected, 'checkpoints': checkpoints})
    return passed


def validate_settings(config):
    settings = config['research_clean_reference']
    sampling = config['purification']
    if (sampling['sampler'] != 'sde' or sampling['noise_steps'] != 120 or sampling['rounds'] != 1
            or sampling['sde']['dt'] != .001 or sampling['sde']['N'] != 1000 or sampling['sde']['rand_t']
            or sampling.get('clip_sde_output', False) or sampling.get('resize_to_model', True)
            or sampling.get('response_correction') or settings['interval'] != [16, 0]):
        raise ValueError('This protocol requires the native VP-SDE120 and late 16-step interval')
    positive = ('kappa', 'huber_beta', 'local_gradient_share', 'learning_rate', 'max_steps', 'smoke_steps',
                'batch_size', 'eval_batch_size', 'calibration_batches', 'save_every', 'bootstrap_repetitions',
                'roi_size', 'max_points', 'point_radius', 'width')
    if any(not math.isfinite(settings[key]) or settings[key] <= 0 for key in positive):
        raise ValueError('Fixed-reference settings must be finite and positive')
    if (len(set(settings['seeds'])) < 2 or not 0 <= settings['clean_tolerance'] < 1
            or not 0 < settings['strength_match_tolerance'] < 1
            or any(not 0 < s <= 1 for s in settings['strength_grid'])):
        raise ValueError('Invalid evaluation seed or gate configuration')
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('preflight', 'smoke', 'train', 'diagnostic', 'confirmation', 'test', 'run'))
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--root', required=True)
    parser.add_argument('--device', help='Override config device, e.g. cuda:0')
    parser.add_argument('--set', action='append', default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    validate_settings(config)
    torch.set_num_threads(int(config.get('cpu_threads', 2)))
    root = resolve_path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or config['device'])
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    with run_lock(root / 'run.lock'):
        try:
            run(config, root, device, args.stage)
        except (Exception, KeyboardInterrupt) as error:
            atomic_json(root / 'state.json', {'status': 'needs_attention', 'stage': args.stage,
                                             'error': type(error).__name__, 'message': str(error)})
            raise


def run(config, root, device, stage):
    import yaml
    base, base_info = make_base(config, device)
    data, pairs = load_pairs(config, 'train')
    val, val_pairs = load_pairs(config, 'val')
    if len(data) != 2334 or len(val) != 413:
        raise ValueError('MSTAR v3 training and validation counts differ')
    freeze = frozen_identity(config, base_info, data, pairs)
    protocol = {'frozen': freeze, 'settings': config['research_clean_reference'],
                'classifier_sha256': cached_hash(resolve_path(config['paths']['base_classifier'])),
                'classifier_config': config['classifier'], 'device': str(device)}
    identity = json_hash(protocol)
    save_fixed_json(root / 'run_identity.json', {'sha256': identity, **protocol})
    config_path = root / 'config.resolved.yaml'
    rendered = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    if config_path.exists() and config_path.read_text(encoding='utf-8') != rendered:
        raise ValueError('Run configuration differs; use a new root')
    config_path.write_text(rendered, encoding='utf-8')
    invocation = root / 'commands.jsonl'
    with invocation.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'argv': sys.argv, 'device': str(device), 'time': time.time()}) + '\n')
    preflight(root, config, base, data, pairs, val, val_pairs, device)
    stages = ('smoke', 'train', 'diagnostic', 'confirmation', 'test') if stage == 'run' else (stage,)
    indices = read(root / 'split.json')['indices']
    for current in stages:
        atomic_json(root / 'state.json', {'status': 'running', 'stage': current})
        if current in ('smoke', 'train'):
            for group in GROUPS[1:]:
                train_control(config, root, group, base, data, pairs, identity, device, smoke=current == 'smoke')
        if current in ('diagnostic', 'confirmation', 'test'):
            if not run_evaluation(config, root, device, base, identity, indices, current):
                atomic_json(root / 'state.json', {'status': 'validation_gate_not_met', 'stage': current})
                return
        atomic_json(root / 'state.json', {'status': 'completed', 'stage': current,
                                         'scope': 'workflow only' if current in ('preflight', 'smoke') else current})
