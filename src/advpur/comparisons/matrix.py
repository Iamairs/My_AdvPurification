"""Expand and execute a reproducible sequential experiment matrix."""
from datetime import datetime
import itertools
import json
import re
import subprocess
import sys
import uuid

import yaml

from ..common.artifacts import atomic_json, json_hash
from ..common.config import ROOT, load_config, resolve_path


def expand_matrix(spec):
    cases = spec.get('cases', [])
    if not cases:
        raise ValueError('Matrix requires explicit cases with method configuration and overlays')
    axes = spec.get('axes', {})
    if any(not isinstance(values, list) or not values for values in axes.values()):
        raise ValueError('Every matrix axis must be a nonempty list')
    jobs, names = [], set()
    combinations = list(itertools.product(*axes.values()))
    for case in cases:
        name = case['name']
        if not re.fullmatch(r'[\w.-]+', name) or name in names:
            raise ValueError('Case names must be unique safe directory names')
        names.add(name)
        task = case.get('task', spec.get('task', 'evaluate'))
        if task not in {'evaluate', 'verify_resources', 'train_classifier', 'train_diffusion', 'train_expert', 'build_expert_data', 'build_references', 'train_augmented_classifier', 'train_sgcif'}:
            raise ValueError('Unsupported matrix task')
        if task == 'train_expert' and case.get('role') not in {'clean', 'adversarial', 'purified'}:
            raise ValueError('Expert matrix case requires role')
        for index, values in enumerate(combinations):
            settings = {**spec.get('set', {}), **case.get('set', {}), **dict(zip(axes, values))}
            overrides = [key+'='+json.dumps(value, ensure_ascii=False) for key, value in settings.items()]
            overlays = [*spec.get('overlays', []), *case.get('overlays', [])]
            config = load_config(case['config'], overrides, overlays=overlays)
            allowed = {'shared': {'evaluate', 'verify_resources', 'train_classifier'},
                       'diffpure': {'evaluate', 'train_diffusion'},
                       'rrpd': {'evaluate', 'train_diffusion', 'train_expert', 'build_expert_data'},
                       'sar_adp': {'evaluate', 'train_diffusion', 'build_references', 'train_augmented_classifier'},
                       'sgcif_vae': {'evaluate', 'train_sgcif'}}
            if task not in allowed[config['method']]:
                raise ValueError(f'Matrix task {task} is not available for {config["method"]}')
            if task == 'train_diffusion' and config.get('diffusion', {}).get('backend') == 'score_sde':
                raise ValueError('Original score-sde training is upstream; select a native guided/DDPM training configuration')
            command = [sys.executable, '-X', 'utf8', str(ROOT/'run.py'), task, '--config', case['config']]
            for overlay in overlays: command += ['--overlay', overlay]
            for override in overrides: command += ['--set', override]
            if case.get('role'): command += ['--role', case['role']]
            jobs.append({'id': f'{name}__{index:04d}', 'task': task, 'axes': dict(zip(axes, values)),
                         'command': command, 'config': config, 'config_sha256': json_hash(config)})
    return jobs


def execute_matrix(path, *, dry_run=False, continue_on_error=False):
    source = resolve_path(path)
    spec = yaml.safe_load(source.read_text(encoding='utf-8'))
    jobs = expand_matrix(spec)
    if dry_run:
        for job in jobs:
            print(json.dumps({'id': job['id'], 'task': job['task'], 'method': job['config']['method'],
                              'dataset': job['config']['dataset']['name'], 'classifier': job['config']['classifier']['name'],
                              'axes': job['axes'], 'command': job['command']}, ensure_ascii=False))
        print(f'MATRIX_JOBS={len(jobs)}')
        return None
    name = spec.get('name', source.stem)
    if not re.fullmatch(r'[\w.-]+', name): raise ValueError('Matrix name must be safe')
    output = resolve_path(spec.get('output_root', 'outputs'))/'comparisons/matrices'/name/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    record = {'status': 'running', 'source': str(source), 'purpose': 'Separate comparisons by dataset, classifier and attack protocol', 'jobs': []}
    atomic_json(output/'plan.json', jobs)
    for job in jobs:
        print('MATRIX_JOB='+job['id'], flush=True)
        directory = output/job['id']; directory.mkdir()
        (directory/'config.resolved.yaml').write_text(yaml.safe_dump(job['config'], allow_unicode=True, sort_keys=False), encoding='utf-8')
        with (directory/'console.log').open('w', encoding='utf-8') as stream:
            result = subprocess.run(job['command'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, text=True, encoding='utf-8')
        lines = (directory/'console.log').read_text(encoding='utf-8').splitlines()
        run_dir = next((line.split('=', 1)[1] for line in lines if line.startswith('RUN_DIR=')), None)
        item = {key: job[key] for key in ('id', 'task', 'axes', 'command', 'config_sha256')}
        item.update(status='completed' if result.returncode == 0 else 'failed', exit_code=result.returncode, run_dir=run_dir)
        record['jobs'].append(item)
        atomic_json(output/'matrix.json', record)
        if result.returncode and not continue_on_error:
            record['status'] = 'failed'; atomic_json(output/'matrix.json', record)
            raise RuntimeError(f'Matrix job failed: {job["id"]}; inspect {directory/"console.log"}')
    record['status'] = 'completed' if all(j['status'] == 'completed' for j in record['jobs']) else 'failed'
    atomic_json(output/'matrix.json', record)
    print('MATRIX_DIR='+str(output))
    if record['status'] == 'failed': raise RuntimeError('Some matrix jobs failed')
    return output
