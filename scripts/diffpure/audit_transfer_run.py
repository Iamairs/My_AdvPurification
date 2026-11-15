"""Audit a completed DiffPure run or its shared classifier control on saved attacks."""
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
from advpur.common.data import dataset_fingerprint, make_dataset
from advpur.common.evaluation.saved_transfer import SavedTransferInputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run = resolve_path(args.run)
    meta = json.loads((run / 'metadata.json').read_text(encoding='utf-8-sig'))
    config = yaml.safe_load((run / 'config.resolved.yaml').read_text(encoding='utf-8-sig'))
    assert meta['status'] == 'completed' and meta['method'] in {'diffpure', 'shared'}
    data = make_dataset(config, config['evaluation'].get('split', 'test'))
    fingerprint = dataset_fingerprint(data)
    assert fingerprint == meta['artifacts']['data']
    source = SavedTransferInputs(config['evaluation']['attack_source_run'], data, fingerprint,
                                 config['attacks'], meta['artifacts']['blind_attack_classifier'])
    assert source.provenance == meta['artifacts']['saved_transfer_source']
    rows = []
    per_attack = {name: {'max_linf': 0.0, 'max_l2': 0.0} for name in source.cases}
    offset = 0
    journals = sorted((run / 'metrics/batches').glob('*.pt'))
    for index, path in enumerate(journals):
        batch = torch.load(path, map_location='cpu', weights_only=True)
        assert batch['batch'] == index
        batch_rows = batch['rows']
        original = [data[i] for i in range(offset, offset + len(batch_rows))]
        images = torch.stack([item[0] for item in original])
        labels = torch.tensor([item[1] for item in original])
        ids = [item[2] for item in original]
        assert ids == [r['sample_id'] for r in batch_rows]
        assert labels.tolist() == [r['label'] for r in batch_rows]
        for name, case in source.cases.items():
            adv = source.batch(name, images, labels, ids)
            delta = (adv - images).flatten(1)
            linf, l2 = delta.abs().amax(1), delta.norm(dim=1)
            budget = linf if case['norm'] == 'linf' else l2
            assert budget.max() <= case['epsilon'] + 2e-6
            assert torch.allclose(linf, torch.tensor([r[name + '_linf'] for r in batch_rows]), atol=1e-6, rtol=1e-5)
            assert torch.allclose(l2, torch.tensor([r[name + '_l2'] for r in batch_rows]), atol=1e-6, rtol=1e-5)
            per_attack[name]['max_linf'] = max(per_attack[name]['max_linf'], float(linf.max()))
            per_attack[name]['max_l2'] = max(per_attack[name]['max_l2'], float(l2.max()))
        rows.extend(batch_rows)
        offset += len(batch_rows)
    assert offset == len(data)
    with (run / 'metrics/per_sample.csv').open(encoding='utf-8-sig', newline='') as stream:
        exported = list(csv.DictReader(stream))
    assert len(exported) == len(rows)
    for row, saved in zip(rows, exported):
        assert {key: str(value) for key, value in row.items()} == saved
    summary = json.loads((run / 'metrics/summary.json').read_text(encoding='utf-8-sig'))
    assert summary['count'] == len(rows)
    assert summary['clean_correct'] == sum(r['clean_correct'] for r in rows)
    union = sum(r['all_attacks_correct'] for r in rows)
    assert summary['empirical_union_accuracy'] == union / len(rows)
    results = {}
    for name in source.cases:
        correct = sum(r[name + '_correct'] for r in rows)
        assert summary['attacks'][name]['correct'] == correct
        results[name] = {'correct': correct, 'accuracy': correct / len(rows), **per_attack[name]}
    report = {'complete_experiment_audited': True, 'count': len(rows),
              'clean_correct': summary['clean_correct'], 'clean_accuracy': summary['clean_accuracy'],
              'attacks': results, 'union_correct': union,
              'saved_transfer_source': source.provenance,
              'scope': 'Full manifest, unchanged saved attack source, source file hashes, pixel budgets, journal/CSV/summary. Stochastic DiffPure outputs are not replayed.'}
    atomic_json(run / 'metrics/saved_transfer_audit.json', report)
    print(json.dumps({'run': str(run), 'count': len(rows), 'clean_correct': summary['clean_correct'],
                      'attacks': results}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
