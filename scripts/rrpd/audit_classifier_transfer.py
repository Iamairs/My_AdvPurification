"""Audit saved RRPD transfer inputs and replay their original target classifier."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset, dataset_fingerprint
from advpur.common.models.classifier import base_classifier_path, load_classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--partial-batches', type=int, help='Audit a fixed completed journal prefix; never certifies full evaluation')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run = resolve_path(args.run)
    config = yaml.safe_load((run / 'config.resolved.yaml').read_text(encoding='utf-8-sig'))
    meta = json.loads((run / 'metadata.json').read_text(encoding='utf-8-sig'))
    partial = args.partial_batches is not None
    assert not partial or args.partial_batches > 0
    assert config['method'] == 'rrpd' and (partial or meta['status'] == 'completed')
    cases = {case['name']: case for case in config['attacks']}
    assert cases and all(c['target'] == 'classifier' for c in cases.values())
    data = make_dataset(config, config['evaluation'].get('split', 'test'))
    fingerprint = dataset_fingerprint(data)
    assert fingerprint == meta['artifacts']['data']
    identity = meta['artifacts']['blind_attack_classifier']
    assert file_hash(resolve_path(identity['path'])) == identity['sha256']
    device = torch.device(args.device)
    model, _ = load_classifier(base_classifier_path(config), device, data.classes,
                               expected_data=fingerprint, settings=config.get('base_classifier', config['classifier']))
    assert resolve_path(base_classifier_path(config)) == resolve_path(identity['path'])
    model.eval()
    totals = {name: {'count': 0, 'base_correct': 0, 'rrpd_correct': 0,
                      'rrpd_recovers_base_wrong': 0, 'rrpd_loses_base_correct': 0,
                      'max_linf': 0.0, 'max_l2': 0.0} for name in cases}
    offset, base_clean, base_union, rrpd_union = 0, 0, 0, 0
    exported = []
    journals = sorted((run / 'metrics/batches').glob('*.pt'))
    if partial:
        assert len(journals) >= args.partial_batches
        journals = journals[:args.partial_batches]
    for index, path in enumerate(journals):
        journal = torch.load(path, map_location='cpu', weights_only=True)
        assert journal['batch'] == index
        rows = journal['rows']
        original = [data[i] for i in range(offset, offset + len(rows))]
        images = torch.stack([v[0] for v in original])
        labels = torch.tensor([v[1] for v in original])
        ids = [v[2] for v in original]
        assert ids == [r['sample_id'] for r in rows]
        assert labels.tolist() == [r['label'] for r in rows]
        with torch.no_grad():
            clean_pred = model(images.to(device)).argmax(1).cpu()
        clean_correct = clean_pred.eq(labels)
        base_clean += int(clean_correct.sum())
        union = clean_correct.clone()
        rr_union = torch.tensor([bool(r['clean_correct']) for r in rows])
        batch_export = [{'sample_id': sid, 'label': int(y), 'base_clean_prediction': int(p),
                         'base_clean_correct': int(ok)}
                        for sid, y, p, ok in zip(ids, labels, clean_pred, clean_correct)]
        for name, case in cases.items():
            saved = torch.load(run / 'adversarial' / name / path.name, map_location='cpu', weights_only=True)
            assert saved['sample_ids'] == ids and torch.equal(saved['labels'], labels)
            assert saved['data_fingerprint'] == fingerprint and saved['threat'] == case
            adv = saved['images']
            assert adv.shape == images.shape and torch.isfinite(adv).all()
            assert adv.min() >= 0 and adv.max() <= 1
            delta = (adv - images).flatten(1)
            linf, l2 = delta.abs().amax(1), delta.norm(dim=1)
            norm = {'linf': linf, 'l2': l2}[case['norm']]
            assert norm.max() <= case['epsilon'] + 2e-6
            for metric, values in [('linf', linf), ('l2', l2)]:
                assert torch.allclose(values, torch.tensor([r[name + '_' + metric] for r in rows]), atol=1e-6, rtol=1e-5)
            with torch.no_grad():
                predictions = model(adv.to(device)).argmax(1).cpu()
            correct = predictions.eq(labels)
            rr_correct = torch.tensor([bool(r[name + '_correct']) for r in rows])
            assert rr_correct.tolist() == [r[name + '_prediction'] == r['label'] for r in rows]
            union &= correct
            rr_union &= rr_correct
            total = totals[name]
            total['count'] += len(rows)
            total['base_correct'] += int(correct.sum())
            total['rrpd_correct'] += int(rr_correct.sum())
            total['rrpd_recovers_base_wrong'] += int((~correct & rr_correct).sum())
            total['rrpd_loses_base_correct'] += int((correct & ~rr_correct).sum())
            total['max_linf'] = max(total['max_linf'], float(linf.max()))
            total['max_l2'] = max(total['max_l2'], float(l2.max()))
            for row, prediction, ok in zip(batch_export, predictions, correct):
                row[name + '_base_prediction'] = int(prediction)
                row[name + '_base_correct'] = int(ok)
        assert rr_union.int().tolist() == [r['all_attacks_correct'] for r in rows]
        base_union += int(union.sum())
        rrpd_union += int(rr_union.sum())
        exported.extend(batch_export)
        offset += len(rows)
        if index % 100 == 0:
            print(json.dumps({'audited': offset, 'total': len(data)}), flush=True)
    assert offset > 0
    if not partial:
        summary = json.loads((run / 'metrics/summary.json').read_text(encoding='utf-8'))
        assert offset == len(data) == summary['count']
        assert rrpd_union / offset == summary['empirical_union_accuracy']
    for name, total in totals.items():
        if not partial:
            assert total['rrpd_correct'] == summary['attacks'][name]['correct']
        total['base_accuracy'] = total['base_correct'] / offset
        total['rrpd_accuracy'] = total['rrpd_correct'] / offset
    suffix = '_partial' if partial else ''
    with (run / f'metrics/base_classifier_transfer_replay{suffix}.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(exported[0]))
        writer.writeheader()
        writer.writerows(exported)
    report = {'complete_experiment_audited': not partial, 'count': offset, 'dataset_count': len(data),
              'base_clean_correct': base_clean, 'base_clean_accuracy': base_clean / offset,
              'base_union_correct': base_union, 'rrpd_union_correct': rrpd_union,
              'attacks': totals, 'replay_device': str(device), 'classifier_sha256': identity['sha256'],
              'scope': 'Full saved-input budget/identity audit and deterministic base classifier replay. RRPD predictions checked against journal; randomized defence not replayed. Non-adaptive transfer only; no attack-optimality claim.'}
    atomic_json(run / f'metrics/classifier_transfer_audit{suffix}.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
