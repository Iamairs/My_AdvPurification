"""Independently audit saved attacks against original data and journal rows.

Only deterministic shared classifiers are supported for prediction replay.
Partial audits explicitly do not certify a completed experiment.
"""
from pathlib import Path
import argparse
import json
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset, dataset_fingerprint
from advpur.common.models.classifier import load_classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run = resolve_path(args.run)
    meta = json.loads((run / 'metadata.json').read_text(encoding='utf-8-sig'))
    config = yaml.safe_load((run / 'config.resolved.yaml').read_text(encoding='utf-8-sig'))
    if config['method'] != 'shared':
        raise ValueError('Replay applies only to deterministic undefended classifiers')
    if meta['status'] != 'completed' and not args.allow_partial:
        raise ValueError('Require completed evaluation, or explicitly --allow-partial')
    data = make_dataset(config, config['evaluation'].get('split', 'test'))
    fingerprint = dataset_fingerprint(data)
    assert fingerprint == meta['artifacts']['data'], 'Dataset changed'
    identity = meta['artifacts']['models']['classifier']
    assert file_hash(resolve_path(identity['path'])) == identity['sha256'], 'Classifier changed'
    device = torch.device(args.device)
    model, _ = load_classifier(identity['path'], device, data.classes,
                               expected_data=fingerprint, settings=config['classifier'])
    model.eval()
    attacks = {case['name']: case for case in config['attacks']}
    totals = {name: {'count': 0, 'correct': 0, 'max_linf': 0.0, 'max_l2': 0.0}
              for name in attacks}
    offset, clean_correct, union_correct = 0, 0, 0
    journals = sorted((run / 'metrics/batches').glob('*.pt'))
    for index, path in enumerate(journals):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        assert saved['batch'] == index, 'Journal gap'
        rows = saved['rows']
        original = [data[i] for i in range(offset, offset + len(rows))]
        images = torch.stack([item[0] for item in original])
        labels = torch.tensor([item[1] for item in original])
        ids = [item[2] for item in original]
        assert ids == [row['sample_id'] for row in rows]
        assert labels.tolist() == [row['label'] for row in rows]
        with torch.no_grad():
            prediction = model(images.to(device)).argmax(1).cpu()
        assert prediction.tolist() == [row['clean_prediction'] for row in rows], 'Clean replay differs'
        union = prediction.eq(labels)
        assert union.int().tolist() == [row['clean_correct'] for row in rows]
        clean_correct += int(union.sum())
        for name, case in attacks.items():
            record = torch.load(run / 'adversarial' / name / path.name,
                                map_location='cpu', weights_only=True)
            assert record['sample_ids'] == ids and torch.equal(record['labels'], labels)
            assert record['data_fingerprint'] == fingerprint and record['threat'] == case
            adv = record['images']
            assert adv.shape == images.shape and torch.isfinite(adv).all()
            assert adv.min() >= 0 and adv.max() <= 1
            delta = (adv - images).flatten(1)
            linf, l2 = delta.abs().amax(1), delta.norm(dim=1)
            norm = {'linf': linf, 'l2': l2}[case['norm']]
            assert norm.max() <= float(case['epsilon']) + 2e-6, 'Threat budget violated'
            assert torch.allclose(linf, torch.tensor([r[name+'_linf'] for r in rows]), atol=1e-6, rtol=1e-5)
            assert torch.allclose(l2, torch.tensor([r[name+'_l2'] for r in rows]), atol=1e-6, rtol=1e-5)
            with torch.no_grad():
                prediction = model(adv.to(device)).argmax(1).cpu()
            assert prediction.tolist() == [r[name+'_prediction'] for r in rows], 'Attack replay differs'
            correct = prediction.eq(labels)
            assert correct.int().tolist() == [r[name+'_correct'] for r in rows]
            union &= correct
            total = totals[name]
            total['count'] += len(rows)
            total['correct'] += int(correct.sum())
            total['max_linf'] = max(total['max_linf'], float(linf.max()))
            total['max_l2'] = max(total['max_l2'], float(l2.max()))
        assert union.int().tolist() == [r['all_attacks_correct'] for r in rows]
        union_correct += int(union.sum())
        offset += len(rows)
    complete = meta['status'] == 'completed'
    if complete:
        assert offset == len(data), 'Incomplete journal'
        summary = json.loads((run / 'metrics/summary.json').read_text(encoding='utf-8'))
        assert summary['count'] == offset and summary['clean_correct'] == clean_correct
        assert summary['empirical_union_accuracy'] == union_correct / offset
        for name, total in totals.items():
            assert summary['attacks'][name]['correct'] == total['correct']
    assert offset > 0, 'No completed batches'
    report = {'complete_experiment_audited': complete, 'count': offset,
              'dataset_count': len(data), 'clean_correct': clean_correct,
              'union_correct': union_correct, 'attacks': totals,
              'replay_device': str(device), 'classifier_sha256': identity['sha256'],
              'scope': 'Saved pixels, original IDs/labels/data identity, threat budgets, deterministic prediction replay and journal counts; does not certify attack optimality.'}
    atomic_json(run / 'metrics/saved_attack_audit.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
