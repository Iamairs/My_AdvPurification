"""Audit completed evaluation journals and export confusion matrices without rerunning inference."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from advpur.common.artifacts import atomic_json
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset, dataset_fingerprint


def audit(run):
    run = resolve_path(run)
    meta = json.loads((run / 'metadata.json').read_text(encoding='utf-8-sig'))
    assert meta['status'] == 'completed', 'Require completed run'
    config = yaml.safe_load((run / 'config.resolved.yaml').read_text(encoding='utf-8-sig'))
    data = make_dataset(config, config['evaluation'].get('split', 'test'))
    assert dataset_fingerprint(data) == meta['artifacts']['data']
    summary = json.loads((run / 'metrics/summary.json').read_text(encoding='utf-8-sig'))
    rows = []
    for index, path in enumerate(sorted((run / 'metrics/batches').glob('*.pt'))):
        record = torch.load(path, map_location='cpu', weights_only=True)
        assert record['batch'] == index, 'Journal gap'
        rows.extend(record['rows'])
    with (run / 'metrics/per_sample.csv').open(encoding='utf-8-sig', newline='') as stream:
        exported = list(csv.DictReader(stream))
    assert len(rows) == len(data) == len(exported) == summary['count']
    assert len({r['sample_id'] for r in rows}) == len(rows)
    for index, (row, export) in enumerate(zip(rows, exported)):
        _, label, sid = data[index]
        assert row['sample_id'] == sid and row['label'] == label
        assert {k: str(v) for k, v in row.items()} == export, 'CSV differs from journal'
    names = ['clean'] + list(summary['attacks'])
    results = {}
    for name in names:
        matrix = [[0] * len(data.classes) for _ in data.classes]
        for row in rows:
            label, prediction = row['label'], row[name + '_prediction']
            assert 0 <= prediction < len(data.classes)
            assert row[name + '_correct'] == int(label == prediction)
            matrix[label][prediction] += 1
        correct = sum(matrix[i][i] for i in range(len(matrix)))
        expected = summary['clean_correct'] if name == 'clean' else summary['attacks'][name]['correct']
        assert correct == expected
        results[name] = {'correct': correct, 'accuracy': correct / len(rows),
                         'confusion_matrix_true_rows_predicted_columns': matrix,
                         'per_class': {c: {'count': sum(matrix[i]), 'correct': matrix[i][i],
                                          'accuracy': matrix[i][i] / sum(matrix[i])}
                                       for i, c in enumerate(data.classes)}}
    union = 0
    for row in rows:
        value = int(all(row[name + '_correct'] for name in names))
        assert value == row['all_attacks_correct']
        union += value
    assert union / len(rows) == summary['empirical_union_accuracy']
    report = {'count': len(rows), 'classes': data.classes, 'results': results,
              'union_correct': union, 'data_fingerprint': meta['artifacts']['data'],
              'scope': 'Full manifest identity, journal/CSV/summary consistency and confusion matrices; no stochastic prediction replay or attack-optimality claim.'}
    atomic_json(run / 'metrics/records_audit.json', report)
    print(json.dumps({'run': str(run), 'count': len(rows), 'correct': {n: v['correct'] for n, v in results.items()}}, ensure_ascii=False), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--compare', help='Completed run with the same sample IDs and labels')
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = audit(args.run)
    if args.compare:
        other = audit(args.compare)
        assert [(r['sample_id'], r['label']) for r in rows] == [(r['sample_id'], r['label']) for r in other]
        counts = {'both_correct': 0, 'only_run_correct': 0, 'only_compare_correct': 0, 'both_wrong': 0}
        for a, b in zip(rows, other):
            key = ('both_correct' if b['clean_correct'] else 'only_run_correct') if a['clean_correct'] else ('only_compare_correct' if b['clean_correct'] else 'both_wrong')
            counts[key] += 1
        atomic_json(resolve_path(args.run) / 'metrics/paired_clean_comparison.json',
                    {'run': str(resolve_path(args.run)), 'compare': str(resolve_path(args.compare)), 'count': len(rows), **counts})
        print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    main()
