"""Continue a common bridge EMA for 2000 steps at four fixed ASC weights.

This is an exploratory training intervention, not a test-set model selection.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml

from ...common.artifacts import atomic_json, file_hash
from ...common.config import ROOT, load_config, resolve_path


def run(output, source, weight):
    config = load_config('configs/experiments/research/sar_structure/mstar_bridge_asc_train.yaml', [
        'paths.mstar=/root/datasets/mstar_soc_sqrt_v3',
        f'diffusion.checkpoint={source["checkpoints"]["bridge"]["path"]}',
        'asc_training.labels=data/derived/diffpure/mstar_soc/asc_relax24',
        'asc_training.adversarial_pairs=data/derived/diffpure/mstar_soc/bridge_pairs_20261207'])
    config['seed'] = 20261207
    config['training'].update(max_steps=2000, save_every=2000, log_every=50)
    config.update(workers=2, cpu_threads=2)
    config['asc_training']['weight'] = weight
    if weight == 0:
        config['asc_training'].update(label_mode='none', labels=None)
    config['paths']['outputs'] = str(output / 'strength_training' / f'weight_{weight}')
    config['reproduction'].update(status='diagnostic_weight_ablation',
                                  variant=f'bridge_asc_diagnostic_weight_{weight}')
    path = output / f'strength_weight_{weight}.yaml'
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    log = output / f'strength_weight_{weight}.log'
    started = time.monotonic()
    with log.open('x', encoding='utf-8') as stream:
        subprocess.run([sys.executable, '-u', '-X', 'utf8', '-m',
                        'advpur.research.sar_structure.cuda_graph_training', '--config', str(path)],
                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    runs = [Path(line[8:]) for line in log.read_text(encoding='utf-8').splitlines()
            if line.startswith('RUN_DIR=')]
    assert len(runs) == 1
    run_path = runs[0]
    metadata = json.loads((run_path / 'metadata.json').read_text(encoding='utf-8'))
    assert metadata['status'] == 'completed'
    assert metadata['artifacts']['training_result']['steps'] == 2000
    checkpoint = run_path / 'checkpoints/last.pt'
    result = {'weight': weight, 'run': str(run_path), 'path': str(checkpoint),
              'sha256': file_hash(checkpoint), 'wall_seconds': time.monotonic() - started,
              'steps': 2000, 'config': str(path)}
    atomic_json(output / f'strength_weight_{weight}.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = resolve_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    # Never overwrite an existing intervention: keep its exact configs and logs.
    assert not any(output.glob('strength_weight_*.log')), 'Use a fresh output directory'
    source = json.loads((ROOT / 'outputs/diffpure/research_bridge_frequency_20261207/pipeline.json')
                        .read_text(encoding='utf-8'))
    initial = source['checkpoints']['bridge']
    assert file_hash(Path(initial['path'])) == initial['sha256']
    started = datetime.now(timezone.utc).isoformat()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda weight: run(output, source, weight), (0, 1, 10, 100)))
    atomic_json(output / 'strength_training.json', {
        'status': 'completed', 'started_at': started,
        'finished_at': datetime.now(timezone.utc).isoformat(), 'models': results,
        'scope': 'Diagnostic continuation from common bridge EMA, 2000 steps, four fixed loss weights.',
        'source_sha256': file_hash(Path(__file__)), 'initial_checkpoint': initial})
    print('completed', flush=True)


if __name__ == '__main__':
    main()
