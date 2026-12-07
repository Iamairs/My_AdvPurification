"""Audit and summarize the validation-only ASC mechanism diagnostics."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import statistics

from ...common.artifacts import atomic_json, file_hash
from ...common.config import resolve_path


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def mean(rows, key):
    return statistics.mean(float(row[key]) for row in rows)


def validation_summary(root, stage):
    metadata = json.loads((root / f'{stage}_validation.json').read_text(encoding='utf-8'))
    assert metadata['status'] == 'completed'
    path = root / f'{stage}_validation.csv'
    assert file_hash(path) == metadata['csv_sha256']
    rows = read_rows(path)
    assert len(rows) == metadata['rows']
    groups = defaultdict(list)
    identities = set(metadata['sample_ids'])
    for row in rows:
        assert all(math.isfinite(float(value)) for key, value in row.items()
                   if key not in {'variant', 'sample_id', 'input_case'})
        groups[row['variant'], row['input_case']].append(row)
    result = {'count': metadata['count'], 'models': {}, 'paired_changes': {}}
    lookup = {}
    for (variant, case), part in groups.items():
        by_id = {row['sample_id']: row for row in part}
        assert len(part) == len(by_id) == metadata['count'] and set(by_id) == identities
        lookup[variant, case] = by_id
        values = {'correct': sum(int(row['correct']) for row in part),
                  'asc_mse': mean(part, 'asc_contrast_mse'),
                  'uniform_mse': mean(part, 'uniform_contrast_mse'),
                  'image_mse': mean(part, 'image_mse'),
                  'classifier_ce': mean(part, 'classifier_ce')}
        if stage == 'original':
            values.update(oracle_correct=sum(int(row['oracle_correct']) for row in part),
                          oracle_asc_mse=mean(part, 'oracle_asc_contrast_mse'),
                          oracle_ce=mean(part, 'oracle_classifier_ce'),
                          gradient_cosine=mean(part, 'local_vs_classification_gradient_cosine'),
                          gradient_negative_fraction=statistics.mean(
                              float(row['local_vs_classification_gradient_cosine']) < 0 for row in part))
            assert all(float(row['oracle_asc_contrast_mse']) <=
                       float(row['asc_contrast_mse']) + 1e-7 for row in part)
            values['oracle_loss_reduction'] = 1 - values['oracle_asc_mse'] / values['asc_mse']
            values['oracle_gained'] = sum(int(row['oracle_correct']) > int(row['correct']) for row in part)
            values['oracle_lost'] = sum(int(row['oracle_correct']) < int(row['correct']) for row in part)
        result['models'].setdefault(variant, {})[case] = values
    for variant in result['models']:
        result['models'][variant]['both_correct'] = sum(
            all(int(lookup[variant, case][sid]['correct']) for case in ('clean', 'saved_val_PGD10'))
            for sid in identities)
    controls = [('bridge_ema', 'bridge_asc_ema')] if stage == 'original' else [
        (f'weight_0_{kind}', f'weight_{weight}_{kind}')
        for kind in ('raw', 'ema') for weight in (1, 10, 100)]
    for base, treatment in controls:
        changes = {}
        for case in ('clean', 'saved_val_PGD10'):
            a, b = lookup[base, case], lookup[treatment, case]
            changes[case] = {'gained': sum(int(b[s]['correct']) > int(a[s]['correct']) for s in identities),
                             'lost': sum(int(b[s]['correct']) < int(a[s]['correct']) for s in identities),
                             'asc_loss_reduction': 1 - mean(list(b.values()), 'asc_contrast_mse')
                             / mean(list(a.values()), 'asc_contrast_mse')}
        result['paired_changes'][f'{base}_vs_{treatment}'] = changes
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = resolve_path(args.output)
    diagnostics = json.loads((root / 'diagnostics.json').read_text(encoding='utf-8'))
    assert diagnostics['status'] == 'completed'
    summary = {'scope': 'Exploratory validation mechanism diagnostics; not formal test results.',
               'labels': diagnostics['label_summary'],
               'parameter_distances': diagnostics['parameter_distances']}
    gradients = read_rows(root / 'gradient_diagnostics.csv')
    summary['gradients'] = {}
    for timestep in diagnostics['times']:
        part = [row for row in gradients if row['variant'] == 'bridge_ema'
                and int(row['timestep']) == timestep]
        summary['gradients'][str(timestep)] = {
            key: mean(part, key) for key in ('asc_to_base_gradient_ratio', 'asc_base_cosine')}
    reconstructed = read_rows(root / 'one_step_reconstruction.csv')
    summary['one_step'] = {}
    for timestep in diagnostics['times']:
        summary['one_step'][str(timestep)] = {}
        for variant in ('bridge_ema', 'bridge_asc_ema', 'bridge_raw', 'bridge_asc_raw'):
            part = [row for row in reconstructed if row['variant'] == variant
                    and int(row['timestep']) == timestep]
            assert len(part) == diagnostics['label_sample_count']
            summary['one_step'][str(timestep)][variant] = {
                key: mean(part, key) for key in ('asc_loss', 'image_mse', 'uniform_contrast_loss')}
    for stage in ('original', 'strength'):
        summary[stage] = validation_summary(root, stage)
    atomic_json(root / 'summary.json', summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
