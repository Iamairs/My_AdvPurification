"""Complete the clean-preservation A/B study after the screening review."""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from ...common.artifacts import atomic_json, file_hash, json_hash, seed_everything
from ...common.config import ROOT, load_config, resolve_path
from .clean_preservation import run as diagnose
from .clean_training import train
from .clean_formal_evaluation import evaluate_test, archive_results


GROUPS = ('d0', 'd1', 'b0', 'b1')
SEEDS = (20261114, 20261208)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def wait_for_gpu(gpu, minimum_free):
    while True:
        output = subprocess.check_output([
            'nvidia-smi', f'--id={gpu}', '--query-gpu=memory.free',
            '--format=csv,noheader,nounits'], text=True)
        if int(output.strip()) >= minimum_free:
            return
        print(f'Waiting for GPU {gpu}: {minimum_free} MiB free required; other jobs stay running.', flush=True)
        time.sleep(30)


def final_rows(folder, part, model, seed):
    manifest = read(folder / model / f'{part}_{seed}.json')
    path = folder / model / f'{part}_{seed}.csv'
    if manifest.get('status') != 'completed' or file_hash(path) != manifest['csv_sha256']:
        raise ValueError(f'Incomplete or changed diagnostic: {path}')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if int(row['stage']) == 120]
    clean = {r['sample_id']: r for r in rows if r['case'] == 'clean'}
    pgd = {r['sample_id']: r for r in rows if r['case'] == 'pgd10'}
    if len(rows) != manifest['count'] * 2 or len(clean) != manifest['count'] or clean.keys() != pgd.keys():
        raise ValueError(f'Wrong coverage or duplicate IDs: {path}')
    return {sid: {'sample_id': sid, 'original_correct': int(c['original_correct']),
                  'clean_correct': int(c['correct']), 'pgd_correct': int(pgd[sid]['correct']),
                  'clean_mse': float(c['mse_clean']), 'pgd_mse': float(pgd[sid]['mse_clean'])}
            for sid, c in clean.items()}


def metrics(rows):
    values = list(rows.values())
    return {'count': len(values), 'original_correct': sum(r['original_correct'] for r in values),
            'clean_correct': sum(r['clean_correct'] for r in values),
            'flips': sum(r['original_correct'] and not r['clean_correct'] for r in values),
            'pgd_correct': sum(r['pgd_correct'] for r in values),
            'clean_mse': float(np.mean([r['clean_mse'] for r in values])),
            'pgd_mse': float(np.mean([r['pgd_mse'] for r in values]))}


def review(folder, part):
    records = {(m, s): final_rows(folder, part, m, s) for m in GROUPS for s in SEEDS}
    comparisons = []
    passed = {'d1': True, 'b1': True}
    for model, reference in (('d1', 'd0'), ('b1', 'b0')):
        for seed in SEEDS:
            left, right = records[model, seed], records[reference, seed]
            if left.keys() != right.keys() or any(left[k]['original_correct'] != right[k]['original_correct'] for k in left):
                raise ValueError('Comparison IDs or original-correct denominator changed')
            candidate, baseline = metrics(left), metrics(right)
            pgd_delta = (candidate['pgd_correct'] - baseline['pgd_correct']) / candidate['count']
            supported = candidate['flips'] < baseline['flips'] and pgd_delta >= -.01
            passed[model] &= supported
            counts = {}
            for case in ('clean', 'pgd'):
                changes = [left[k][case + '_correct'] - right[k][case + '_correct'] for k in left]
                counts[case] = {'gains': sum(d > 0 for d in changes), 'losses': sum(d < 0 for d in changes)}
            comparisons.append({'candidate': model, 'reference': reference, 'seed': seed,
                                'candidate_metrics': candidate, 'reference_metrics': baseline,
                                'pgd_accuracy_delta': pgd_delta, 'gate_passed': supported, 'paired': counts})
    return {'part': part, 'comparisons': comparisons,
            'supported_candidates': [m for m in ('d1', 'b1') if passed[m]],
            'policy': 'Both seeds: fewer originally-correct clean flips; PGD10 loss <= 1 percentage point. Classification evidence alone does not establish structural preservation.'}


def preserve_screening(root):
    archive = root / 'screening_archive'
    hashes = {}
    for group in GROUPS:
        hashes[group] = {}
        for name, target_name in (('last.pt', 'screening_2000.pt'), ('best.pt', 'screening_2000_best.pt'),
                                  ('metadata.json', 'screening_2000_metadata.json')):
            source = root / 'training' / group / name
            target = archive / group / target_name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                if read(source.parent / 'metadata.json')['steps'] != 2000:
                    raise ValueError('Cannot reconstruct the 2000-step archive from later training')
                shutil.copy2(source, target)
            hashes[group][target_name] = file_hash(target)
        metadata = read(archive / group / 'screening_2000_metadata.json')
        if metadata['steps'] != 2000 or metadata['checkpoint_sha256'] != hashes[group]['screening_2000.pt']:
            raise ValueError('Screening checkpoint archive verification failed')
    atomic_json(root / 'screening_archive' / 'manifest.json', hashes)
    return hashes


def diagnose_models(root, config_path, classifier, gpu, folder, models):
    diagnose(SimpleNamespace(config=str(config_path), output=str(root / folder), gpu=gpu,
                             part='confirmation', seeds=list(SEEDS), batch_size=32,
                             models=models, classifier=str(classifier)))


def run(root, config_path, classifier, gpu, minimum_free, publish):
    config = load_config(config_path, [f'paths.base_classifier={classifier}'])
    if file_hash(classifier) != config['classifier']['sha256']:
        raise ValueError('Classifier does not match the pinned December classifier')
    torch.set_num_threads(2)
    seed_everything(config['clean_preservation']['training_seed'])
    source = {str(p.relative_to(ROOT)): file_hash(p) for p in (
        Path(__file__), Path(__file__).with_name('clean_formal_evaluation.py'),
        Path(__file__).with_name('clean_formal_publish.py'),
        Path(__file__).with_name('clean_training.py'), Path(__file__).with_name('clean_preservation.py'),
        Path(__file__).with_name('paired_trajectory.py'))}
    signature = json_hash({'config': config, 'source': source})
    state_path = root / 'formal_state.json'
    state = read(state_path) if state_path.exists() else {'jobs': {}}
    if state.get('signature', signature) != signature:
        if state.get('jobs'):
            raise ValueError('Config/source changed after a formal job began; retain evidence and use a new root')
        atomic_json(root / 'formal_prelaunch_attempt.json', state)
    state.update(signature=signature, source=source, config=config, pid=os.getpid(), gpu=gpu,
                 status='running', publish_requested=publish, updated_at=time.time())
    state.pop('error', None)
    atomic_json(state_path, state)
    (root / 'formal_config.resolved.yaml').write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
    (root / 'formal_command.txt').write_text(subprocess.list2cmdline([sys.executable, *sys.argv]), encoding='utf-8')
    stop = threading.Event()

    def heartbeat():
        while not stop.is_set():
            atomic_json(root / 'formal_heartbeat.json', {
                'pid': os.getpid(), 'status': state['status'], 'current_job': state.get('current_job'),
                'gpu': gpu, 'updated_at': time.time()})
            stop.wait(30)

    threading.Thread(target=heartbeat, daemon=True).start()

    def execute(name, fn, needs_gpu=True):
        if state['jobs'].get(name, {}).get('status') == 'completed':
            return state['jobs'][name].get('result')
        state.update(current_job=name, status='waiting_for_gpu' if needs_gpu else 'running')
        atomic_json(state_path, state)
        if needs_gpu:
            wait_for_gpu(gpu, minimum_free)
            torch.cuda.set_device(gpu)
        state['status'] = 'running'
        state['jobs'][name] = {'status': 'running', 'started_at': time.time()}
        atomic_json(state_path, state)
        result = fn()
        state['jobs'][name].update(status='completed', finished_at=time.time(), result=result)
        atomic_json(state_path, state)
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        return result

    try:
        screening = review(root / 'screen_diagnostic', 'diagnostic')
        atomic_json(root / 'screen_review.json', screening)
        if not screening['supported_candidates']:
            raise ValueError('No candidate passed the screen; archive the null result before extending training')
        state['screening_archive'] = preserve_screening(root)
        atomic_json(state_path, state)
        screen_models = {m: str(root / 'screening_archive' / m / 'screening_2000.pt') for m in GROUPS}
        execute('screen_confirmation', lambda: diagnose_models(
            root, config_path, classifier, gpu, 'screen_confirmation', screen_models))
        screen_confirmation = review(root / 'screen_confirmation', 'confirmation')
        atomic_json(root / 'screen_confirmation_review.json', screen_confirmation)
        # Keep all four prespecified controls and the budget fixed regardless of the confirmation's direction.
        # A null confirmation is evidence against H2, never a reason to retune on confirmation/test.
        atomic_json(root / 'formal_training_protocol.lock.json', {
            'groups': list(GROUPS), 'steps': config['clean_preservation']['formal_steps'],
            'selection': 'common last-step EMA; all four groups; no confirmation/test tuning',
            'screen_confirmation': screen_confirmation, 'signature': signature})
        device = torch.device(f'cuda:{gpu}')
        for group in GROUPS:
            execute(group + '_formal_train', lambda group=group: train(
                config, root, device, group, config['clean_preservation']['formal_steps']))
        for group in GROUPS:
            metadata = read(root / 'training' / group / 'metadata.json')
            if metadata['status'] != 'completed' or metadata['steps'] != config['clean_preservation']['formal_steps']:
                raise ValueError(f'Formal training incomplete: {group}')
            if file_hash(root / 'training' / group / 'last.pt') != metadata['checkpoint_sha256']:
                raise ValueError(f'Formal checkpoint changed: {group}')
        formal_models = {m: str(root / 'training' / m / 'last.pt') for m in GROUPS}
        execute('formal_confirmation', lambda: diagnose_models(
            root, config_path, classifier, gpu, 'formal_confirmation', formal_models))
        confirmed = review(root / 'formal_confirmation', 'confirmation')
        confirmed['limitation'] = 'Same holdout checked at locked 2000 and 10000 steps; no tuning between them, not two independent confirmation datasets.'
        atomic_json(root / 'formal_confirmation_review.json', confirmed)
        protocol = {'signature': signature, 'models': {m: {'path': p, 'sha256': file_hash(p)}
                                                     for m, p in formal_models.items()},
                    'seeds': list(SEEDS), 'batch_size': 32, 'prediction_repeats': 1,
                    'sampling': config['purification'], 'classifier_sha256': file_hash(classifier),
                    'attacks': config['attacks'], 'scope': 'fixed classifier transfer caches',
                    'policy': 'All four prespecified controls, common last-step EMA; no test-set selection'}
        lock_path = root / 'test_protocol.lock.json'
        if lock_path.exists() and read(lock_path) != protocol:
            raise ValueError('Test protocol/weights changed after locking')
        atomic_json(lock_path, protocol)
        for group in GROUPS:
            for seed in SEEDS:
                execute(f'test_{group}_{seed}', lambda group=group, seed=seed: evaluate_test(
                    config, root, group, seed, device, lock_path))
        execute('archive', lambda: archive_results(root, config, screening, confirmed), needs_gpu=False)
        state.update(status='experiments_completed', current_job=None, finished_at=time.time())
        atomic_json(state_path, state)
        if publish:
            state.update(status='publishing', current_job='publish')
            atomic_json(state_path, state)
            from .clean_formal_publish import publish_results
            published = publish_results(root)
            state.update(publication=published)
        state.update(status='completed', current_job=None)
    except BaseException as error:
        state.update(status='needs_attention', error=str(error))
        if state.get('current_job') in state['jobs']:
            state['jobs'][state['current_job']]['status'] = 'failed'
        raise
    finally:
        atomic_json(state_path, state)
        stop.set()
        atomic_json(root / 'formal_heartbeat.json', {
            'pid': os.getpid(), 'status': state['status'], 'current_job': state.get('current_job'),
            'gpu': gpu, 'updated_at': time.time()})


@contextlib.contextmanager
def study_lock(path):
    with path.open('a+b') as stream:
        stream.seek(0)
        stream.write(b'0')
        stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--config', default='configs/experiments/research/sar_structure/mstar_clean_preservation.yaml')
    parser.add_argument('--classifier', required=True)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--minimum-free-mib', type=int, default=7000)
    parser.add_argument('--publish-on-complete', action='store_true', help='Commit and push the verified code/report after all A/B jobs complete')
    args = parser.parse_args()
    root = resolve_path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    with study_lock(root / 'formal_controller.lock'):
        run(root, resolve_path(args.config), resolve_path(args.classifier), args.gpu,
            args.minimum_free_mib, args.publish_on_complete)


if __name__ == '__main__':
    main()
