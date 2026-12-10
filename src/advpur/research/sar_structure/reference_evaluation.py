"""Paired diagnostics and fixed-cache evaluation of the clean-reference controls."""

from collections import Counter
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.data import PairedDataset, dataset_fingerprint, make_dataset
from ...common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from ...methods.diffpure.asc_supervision import LABEL_FORMAT
from .clean_reference import direction_metrics, endpoint, reference_trajectory, rms, roi_bounds
from .collect_visuals import contrast_peaks, heatmap_centers, peak_recall
from .paired_study import batch, classifier, load_pairs, read, write_csv
from .paired_trajectory import entrance_index, sample_drive
from .response import contrast_kernel

GROUPS = ('a0', 'a1', 'a2', 'a3')
CASES = {'pgd': 'pgd_linf8_classifier_transfer', 'aa': 'aa_linf8_classifier_transfer'}


def gradient_directions(output, reference, bounds):
    horizontal = output.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    kernel = torch.stack((horizontal, horizontal.T))[:, None]
    y0, y1, x0, x1 = bounds
    expected, actual = (F.conv2d(image, kernel, padding=1)[..., y0:y1, x0:x1].flatten(2)
                        for image in (reference, output))
    expected_norm = expected.norm(dim=1)
    actual_norm = actual.norm(dim=1)
    indices = expected_norm.argsort(dim=1, descending=True, stable=True)[:, :max(1, expected_norm.shape[1] // 4)]
    cosine = (expected * actual).sum(1) / (expected_norm * actual_norm).clamp_min(1e-12)
    valid = expected_norm.gather(1, indices) > 0
    count = valid.sum(1)
    values = (cosine.gather(1, indices) * valid).sum(1) / count.clamp_min(1)
    return values.masked_fill(count == 0, torch.nan)


def load_relax(data, path):
    if not path:
        return None
    labels = PairedDataset(data, path)
    manifest = labels.manifest
    source = manifest.get('recipe', {}).get('method')
    if (manifest.get('role') != 'clean_asc' or manifest.get('format') != LABEL_FORMAT
            or manifest.get('profile') != 'benchmark' or source != 'relax'):
        raise ValueError('Use a verified benchmark RELAX heatmap manifest')
    for record in data.records:
        if not record.get('source_sha256') or labels.records[record['output']].get('source_sha256') != record['source_sha256']:
            raise ValueError('RELAX heatmap does not match the original chip')
    return labels


def r3_scores(output, clean, centers):
    if centers is None:
        return [None] * len(clean), [None] * len(clean)
    response = [F.conv2d(image, contrast_kernel(image))[:, 0].cpu().numpy() for image in (output, clean)]
    result = [[peak_recall(pts, contrast_peaks(image), radius=3) if len(pts) else None
               for pts, image in zip(centers, array)] for array in response]
    return tuple(result)


def nullable(value):
    value = float(value)
    return value if math.isfinite(value) else None


def telemetry_rows(branch, base, drive, start):
    rows = []
    times = drive.times[start:]
    if len(branch.telemetry) != len(times) - 1:
        raise ValueError('Unexpected number of active correction calls')
    sde = base.rev_vpsde
    for (normal, residual, capped), clock, end in zip(branch.telemetry, times[:-1], times[1:]):
        t = 1 - clock
        sigma = (1 - sde.alphas_cumprod_cont(t)).sqrt()
        beta = sde.beta_0 + t * (sde.beta_1 - sde.beta_0)
        displacement = residual * (end - clock) * beta / (2 * sigma)
        rows.append({'t': int(t * base.N), 'count': len(normal),
                     'ratio_sum': float((residual / normal.clamp_min(1e-12)).sum()),
                     'cap_count': int(capped.sum()), 'image_rms_sum': float(displacement.sum())})
    return rows


def corrected_case(model, branch, base, data, prefix, drive, start):
    if branch is None:
        return endpoint(base, prefix, drive, start, data.shape), []
    branch.telemetry = []
    try:
        output = endpoint(model, prefix, drive, start, data.shape)
        return output, telemetry_rows(branch, base, drive, start)
    finally:
        branch.telemetry = None


def _metrics(output, original, baseline, logits, labels, bounds, centers):
    y0, y1, x0, x1 = bounds
    predicted = logits.argmax(1)
    error = (output - original).square()
    r3, r3_self = r3_scores(output, original, centers)
    columns = {'prediction': predicted.tolist(), 'correct': (predicted == labels).long().tolist(),
               'mse': error.flatten(1).mean(1).tolist(),
               'roi_mse': error[..., y0:y1, x0:x1].flatten(1).mean(1).tolist(),
               'rms_change': rms(output - baseline).tolist(),
               'sobel': [nullable(c) for c in gradient_directions(output, original, bounds)],
               'r3': r3, 'r3_self': r3_self, 'mean': output.flatten(1).mean(1).tolist(),
               'spatial_std': output.flatten(1).std(1, correction=0).tolist()}
    keys = tuple(columns)
    return [dict(zip(keys, values)) for values in zip(*(columns[key] for key in keys))]


def summarize(rows, cases):
    summary = {'count': len(rows)}
    for case in cases:
        values = [row[case + '_rms_change'] for row in rows]
        metrics = {key: [row[case + '_' + key] for row in rows if row[case + '_' + key] is not None]
                   for key in ('mse', 'roi_mse', 'sobel', 'r3', 'r3_self', 'mean', 'spatial_std')}
        summary[case] = {'correct': sum(row[case + '_correct'] for row in rows),
                         'prediction_counts': dict(Counter(row[case + '_prediction'] for row in rows)),
                         'rms_change_median': float(np.median(values)),
                         'rms_change_p05_p95': np.quantile(values, [.05, .95]).tolist(),
                         **{key: {'count': len(v), 'mean': float(np.mean(v)) if v else None}
                            for key, v in metrics.items()}}
    summary['joint_correct'] = sum(all(row[case + '_correct'] for case in cases) for row in rows)
    for key in ('attack_ref_rms', 'same_drive_clean_ref_rms', 'pair_rms', 'direction_coefficient', 'direction_perp'):
        values = [row[key] for row in rows if row.get(key) is not None]
        summary[key] = {'count': len(values), 'mean': float(np.mean(values)) if values else None}
    return summary


def evaluate(config, root, device, base, models, identity, part, seed, indices, strengths=None):
    """Evaluate all controls with shared per-input randomness and resumable batches."""
    settings = config['research_clean_reference']
    is_test = part == 'test'
    if is_test:
        data = make_dataset(config, 'test', full=True)
        if len(data) != 2425:
            raise ValueError('Formal MSTAR v3 test requires all 2425 samples')
        indices = list(range(len(data)))
        pairs = None
    else:
        data, pairs = load_pairs(config, 'val')
    clf, clf_info = classifier(config, data, device)
    clf.eval().requires_grad_(False)
    cases = ('clean', 'pgd', 'aa') if is_test else ('clean', 'pgd')
    cache = (MstarStandardAttackInputs(config['evaluation']['standard_mstar_attack_run'], data,
                                       config['attacks'], clf_info) if is_test else None)
    if cache is not None:
        cache_path = root / 'evaluation' / 'locked_test_inputs.json'
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists() and json_hash(read(cache_path)) != json_hash(cache.provenance):
            raise ValueError('Test cache provenance changed between evaluation seeds')
        atomic_json(cache_path, cache.provenance)
    relax = load_relax(data, settings.get('test_relax_labels' if is_test else 'val_relax_labels'))
    ids = [data.records[i]['output'] for i in indices]
    identity = {**identity, 'part': part, 'seed': seed, 'ids': ids, 'data': dataset_fingerprint(data),
                'classifier': clf_info, 'cache': cache.provenance if cache else None,
                'relax': file_hash(relax.root / 'manifest.json') if relax else None, 'strengths': strengths}
    identity_path = root / 'evaluation' / part / str(seed) / 'identity.json'
    directory = identity_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    if identity_path.exists() and json_hash(read(identity_path)) != json_hash(identity):
        raise ValueError(f'Evaluation settings changed for {part}/{seed}')
    atomic_json(identity_path, identity)
    rows = {group: [] for group in models}
    traces = {group: {case: {} for case in cases} for group in models}
    elapsed = 0.
    peak = 0
    first_examples = directory / 'examples.pt'
    for offset in range(0, len(indices), settings['eval_batch_size']):
        current = indices[offset:offset + settings['eval_batch_size']]
        journal = directory / f'batch_{offset:05}.json'
        if journal.exists():
            saved = read(journal)
        else:
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            start_time = time.monotonic()
            if pairs is not None:
                clean, adv, labels, sample_ids = batch(pairs, current, device)
                inputs = {'clean': clean, 'pgd': adv}
            else:
                items = [data[i] for i in current]
                clean = torch.stack([r[0] for r in items]).to(device)
                labels = torch.tensor([r[1] for r in items], device=device)
                sample_ids = [r[2] for r in items]
                inputs = {'clean': clean, **{case: cache.batch(CASES[case], clean, labels, sample_ids)
                                            for case in ('pgd', 'aa')}}
            centers = ([heatmap_centers(relax[i][1][0].cpu().numpy()) for i in current] if relax else None)
            bounds = roi_bounds(clean.shape, settings['roi_size'], settings.get('roi_offset'))
            saved = _evaluate_batch(base, models, inputs, labels, sample_ids, clf, bounds, centers,
                                    settings, seed + offset * 10, pairs is not None)
            if offset == 0:
                from .paired_study import save_tensor
                save_tensor(first_examples, saved.pop('examples'))
            else:
                saved.pop('examples')
            saved['seconds'] = time.monotonic() - start_time
            saved['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
            atomic_json(journal, saved)
        for group, values in saved['rows'].items():
            if [row['sample_id'] for row in values] != [data.records[i]['output'] for i in current]:
                raise ValueError('Evaluation journal has a mismatched batch')
            rows[group].extend(values)
        for group, by_case in saved['traces'].items():
            for case, steps in by_case.items():
                for row in steps:
                    totals = traces[group][case].setdefault(row['t'], Counter())
                    totals.update({key: value for key, value in row.items() if key != 't'})
        elapsed += saved['seconds']
        peak = max(peak, saved['peak_allocated_bytes'])
    reports = {}
    for group, group_rows in rows.items():
        if [row['sample_id'] for row in group_rows] != ids:
            raise ValueError('Evaluation did not cover the locked cohort')
        report = {'group': group, 'part': part, 'seed': seed, 'metrics': summarize(group_rows, cases),
                  'telemetry': {case: [{'t': step, 'count': sums['count'],
                                        'mean_relative_rms': sums['ratio_sum'] / sums['count'],
                                        'cap_fraction': sums['cap_count'] / sums['count'],
                                        'mean_image_rms': sums['image_rms_sum'] / sums['count']}
                                       for step, sums in sorted(values.items(), reverse=True)]
                                for case, values in traces[group].items()},
                  'evaluation_seconds_shared_across_groups': elapsed, 'peak_allocated_bytes': peak}
        csv_path = directory / f'{group}.csv'
        write_csv(csv_path, group_rows)
        report['csv_sha256'] = file_hash(csv_path)
        report['rows'] = group_rows
        atomic_json(directory / f'{group}.json', report)
        reports[group] = report
    return reports


@torch.no_grad()
def _evaluate_batch(base, models, inputs, labels, ids, clf, bounds, centers, settings, seed, paired):
    clean = inputs['clean']
    traces = {name: {} for name in models}
    rows = {name: [dict(sample_id=sid, label=label) for sid, label in zip(ids, labels.tolist())]
            for name in models}
    examples = {'ids': list(ids[:4]), 'input_clean': clean[:4].cpu(), 'input_pgd': inputs['pgd'][:4].cpu()}
    for number, (case, image) in enumerate(inputs.items()):
        drive = sample_drive(base, image, seed + number)
        start = entrance_index(base, drive, settings['interval'])
        prefix, baseline = reference_trajectory(base, image, drive, start)
        if case == 'clean' and paired:
            paired_prefix, attacked_ref = reference_trajectory(base, inputs['pgd'], drive, start)
        for name, (model, branch) in models.items():
            output, trace = ((baseline, []) if branch is None else
                             corrected_case(model, branch, base, image, prefix, drive, start))
            if not torch.isfinite(output).all():
                raise FloatingPointError(f'{name} produced non-finite pixels')
            logits = clf(output)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f'{name} produced non-finite logits')
            metrics = _metrics(output, clean, baseline, logits, labels, bounds, centers)
            for row, values in zip(rows[name], metrics):
                row.update({f'{case}_{key}': value for key, value in values.items()})
            traces[name][case] = trace
            if case in ('clean', 'pgd'):
                examples[f'{name}_{case}'] = output[:4].cpu()
            if case == 'clean' and paired:
                attack_output = (attacked_ref if branch is None else
                                 endpoint(model, paired_prefix, drive, start, clean.shape))
                coefficients = direction_metrics(attack_output, attacked_ref, baseline).tolist()
                measures = zip(rms(attack_output - baseline).tolist(), rms(output - baseline).tolist(),
                               rms(output - attack_output).tolist(), coefficients)
                for row, (attack_rms, clean_rms, pair_rms, (coefficient, perpendicular)) in zip(rows[name], measures):
                    row.update(attack_ref_rms=attack_rms, same_drive_clean_ref_rms=clean_rms, pair_rms=pair_rms,
                               direction_coefficient=nullable(coefficient), direction_perp=nullable(perpendicular))
    for group_rows in rows.values():
        for row in group_rows:
            row['joint_correct'] = int(all(row[case + '_correct'] for case in inputs))
    return {'rows': rows, 'traces': traces, 'examples': examples}


def comparisons(reports, pairs, cases, seeds, repetitions=2000):
    result = []
    for group, ref in pairs:
        for metric in [*(f'{case}_correct' for case in cases), 'joint_correct', 'pgd_sobel', 'pgd_r3']:
            changes, per_seed, common_ids = [], [], None
            for seed in seeds:
                left = {r['sample_id']: r[metric] for r in reports[seed][group]['rows']}
                right = {r['sample_id']: r[metric] for r in reports[seed][ref]['rows']}
                if left.keys() != right.keys() or (common_ids is not None and left.keys() != common_ids):
                    raise ValueError('Bootstrap requires the same sample IDs')
                common_ids = left.keys()
                values = np.array([left[k] - right[k] if left[k] is not None and right[k] is not None else np.nan
                                   for k in sorted(left)])
                finite = values[np.isfinite(values)]
                changes.append(values)
                per_seed.append({'seed': seed, 'count': len(finite), 'better': int((finite > 0).sum()),
                                 'worse': int((finite < 0).sum()), 'mean_delta': nullable(np.mean(finite)) if len(finite) else None})
            matrix = np.stack(changes)
            paired_values = matrix[:, np.isfinite(matrix).all(0)].mean(0)
            rng = np.random.default_rng(20261208)
            estimates = [paired_values[rng.integers(len(paired_values), size=len(paired_values))].mean()
                         for _ in range(repetitions)] if len(paired_values) else []
            result.append({'group': group, 'reference': ref, 'metric': metric, 'per_seed': per_seed,
                           'all_seed_paired_count': len(paired_values),
                           'delta_mean': float(paired_values.mean()) if len(paired_values) else None,
                           'sample_paired_bootstrap95': np.quantile(estimates, [.025, .975]).tolist() if estimates else None})
    return result


def review(reports, seeds, clean_tolerance):
    result = {}
    for group in GROUPS[1:]:
        rows = []
        for seed in seeds:
            values = reports[seed]
            base, candidate, anchor = [values[g]['metrics'] for g in ('a0', group, 'a2')]
            if not base['count'] or base['count'] != candidate['count']:
                raise ValueError('Invalid validation cohort')
            clean_loss = (base['clean']['correct'] - candidate['clean']['correct']) / base['count']
            pgd_delta = candidate['pgd']['correct'] - base['pgd']['correct']
            local = {}
            for key in ('sobel', 'r3'):
                lhs = {r['sample_id']: r['pgd_' + key] for r in values[group]['rows']}
                rhs = {r['sample_id']: r['pgd_' + key] for r in values['a2']['rows']}
                comparable = [lhs[k] - rhs[k] for k in lhs if lhs[k] is not None and rhs[k] is not None]
                local[key] = float(np.mean(comparable)) if comparable else None
            rows.append({'seed': seed, 'clean_loss': clean_loss, 'pgd_delta': pgd_delta,
                         'passes_base': clean_loss <= clean_tolerance and pgd_delta > 0,
                         'local_delta_from_a2': local,
                         'pgd_at_least_a2': candidate['pgd']['correct'] >= anchor['pgd']['correct']})
        structure = (group != 'a3' or (all(r['pgd_at_least_a2'] for r in rows)
                     and any(all((r['local_delta_from_a2'][k] or 0) > 0 for r in rows) for k in ('sobel', 'r3'))))
        result[group] = {'seeds': rows, 'passes': structure and all(r['passes_base'] for r in rows)}
    order = [group for group in result if result[group]['passes']]
    order.sort(key=lambda name: (-sum(r['pgd_delta'] for r in result[name]['seeds']), name))
    return {'groups': result, 'selected': order[0] if order else None}
