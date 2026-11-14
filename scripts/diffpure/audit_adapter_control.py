"""Full-test CPU control for DiffPure image adapters, with no diffusion or attacks."""
import csv
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset, dataset_fingerprint
from advpur.common.models.classifier import classifier_identity, load_classifier
from advpur.common.models.image_io import prepare_model_input, restore_model_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', help='Optional fresh diagnostic directory')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run = resolve_path(args.run)
    destination = resolve_path(args.output) if args.output else run / 'diagnostics/adapter_control'
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, destination / 'control.py')
    started = datetime.now(timezone.utc).isoformat()
    atomic_json(destination / 'status.json', {'status': 'running', 'started_at': started,
                                             'scope': 'CPU adapter-only control; no diffusion or attacks.'})
    config_path = run / 'config.resolved.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
    meta = json.loads((run / 'metadata.json').read_text(encoding='utf-8-sig'))
    data = make_dataset(config, config['evaluation'].get('split', 'test'))
    fingerprint = dataset_fingerprint(data)
    assert fingerprint == meta['artifacts']['data']
    identity = meta['artifacts']['models']['classifier']
    model, loaded = load_classifier(identity['path'], 'cpu', data.classes,
                                    expected_data=fingerprint, settings=config['classifier'])
    assert classifier_identity(loaded) == classifier_identity(identity)
    rows = []
    max_delta, sum_abs_delta, num_pixels = 0.0, 0.0, 0
    clock = time.perf_counter()
    loader = torch.utils.data.DataLoader(data, batch_size=16, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for images, labels, ids in loader:
            encoded = prepare_model_input(images, config['diffusion']['model'],
                                          config['purification'].get('resize_to_model', True))
            adapted = restore_model_output((encoded + 1) / 2, images.shape, config['purification'])
            assert adapted.shape == images.shape and torch.isfinite(adapted).all()
            assert adapted.min() >= 0 and adapted.max() <= 1
            original_pred = model(images).argmax(1)
            adapted_pred = model(adapted).argmax(1)
            delta = (adapted - images).abs()
            max_delta = max(max_delta, float(delta.max()))
            sum_abs_delta += float(delta.double().sum())
            num_pixels += delta.numel()
            rows.extend({'sample_id': sid, 'label': int(y), 'original_prediction': int(a),
                         'adapter_prediction': int(b), 'original_correct': int(a == y),
                         'adapter_correct': int(b == y)}
                        for sid, y, a, b in zip(ids, labels, original_pred, adapted_pred))
            if len(rows) % 256 == 0:
                print(json.dumps({'adapter_control_evaluated': len(rows), 'total': len(data)}), flush=True)
    assert len(rows) == len(data) == fingerprint['full_count']
    assert [r['sample_id'] for r in rows] == [r['output'] for r in data.records]
    results = {}
    for name in ('original', 'adapter'):
        matrix = [[0] * len(data.classes) for _ in data.classes]
        for row in rows:
            matrix[row['label']][row[name + '_prediction']] += 1
        correct = sum(r[name + '_correct'] for r in rows)
        results[name] = {'correct': correct, 'accuracy': correct / len(rows),
                         'confusion_matrix_true_rows_predicted_columns': matrix,
                         'per_class': {c: {'count': sum(matrix[i]), 'correct': matrix[i][i]}
                                       for i, c in enumerate(data.classes)}}
    paired = {name: 0 for name in ('both_correct', 'original_only_correct', 'adapter_only_correct', 'both_wrong')}
    for row in rows:
        key = ('both_correct' if row['adapter_correct'] else 'original_only_correct') if row['original_correct'] else ('adapter_only_correct' if row['adapter_correct'] else 'both_wrong')
        paired[key] += 1
    report = {'status': 'completed', 'started_at': started, 'finished_at': datetime.now(timezone.utc).isoformat(),
              'scope': 'Full-test deterministic CPU adapter-only diagnostic. No diffusion, noise or attacks. Does not certify or replace the ongoing DiffPure full-system experiment.',
              'count': len(rows), 'data': fingerprint, 'classifier': loaded,
              'parent_run': str(run), 'parent_config_sha256': file_hash(config_path),
              'script_sha256': file_hash(destination / 'control.py'),
              'image_io_sha256': file_hash(ROOT / 'src/advpur/common/models/image_io.py'),
              'python': sys.executable, 'torch': torch.__version__, 'device': 'cpu', 'threads': 2,
              'transform': 'prepare_model_input: repeat gray to RGB, bilinear 128->256, [0,1]->[-1,1]; inverse range; restore_model_output: first channel, bilinear 256->128; align_corners=False.',
              'results': results, 'paired': paired,
              'changed_predictions': sum(r['original_prediction'] != r['adapter_prediction'] for r in rows),
              'max_pixel_delta': max_delta, 'mean_absolute_pixel_delta': sum_abs_delta / num_pixels,
              'evaluation_wall_seconds': time.perf_counter() - clock}
    with (destination / 'per_sample.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report['per_sample_sha256'] = file_hash(destination / 'per_sample.csv')
    atomic_json(destination / 'report.json', report)
    atomic_json(destination / 'status.json', {k: report[k] for k in ('status', 'started_at', 'finished_at', 'scope', 'count')})
    print(json.dumps({'path': str(destination), 'count': len(rows), 'results': {k: {'correct': v['correct'], 'accuracy': v['accuracy']} for k, v in results.items()}, 'paired': paired}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

