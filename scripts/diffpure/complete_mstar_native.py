"""Finish an existing MSTAR prior run, select strength on val, then audit full test.

Never restarts training or reads test metrics to select a purification strength.
Run under cv_env; --gpu controls the physical GPU visible to child evaluations.
"""
from __future__ import annotations

import argparse
import copy
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import load_config, resolve_path, validate_config
from advpur.common.data import dataset_fingerprint, make_dataset
from advpur.common.models.diffusion import load_diffusion


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def wait_training(pid, run):
    if read_json(run / 'metadata.json')['status'] == 'completed':
        return
    require(os.name == 'nt' and pid > 0, 'Live Windows training PID required for this waiter')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000, False, pid)
    require(handle, f'Training handle {pid} unavailable; refusing to restart')
    try:
        while True:
            result = kernel.WaitForSingleObject(handle, 60000)
            if result == 0:
                return
            require(result == 258, f'Training wait failed: {result}')
    finally:
        kernel.CloseHandle(handle)


def audit_training(run, destination):
    meta = read_json(run / 'metadata.json')
    config = yaml.safe_load((run / 'config.resolved.yaml').read_text(encoding='utf-8-sig'))
    require(meta['status'] == 'completed' and meta['method'] == 'diffpure'
            and meta['task'] == 'train_diffusion', 'Require completed DiffPure prior training')
    require(config['profile'] == 'benchmark' and config['diffusion']['checkpoint'] is None,
            'Require native benchmark training from scratch')
    require(config['reproduction']['prior_training_domain'] == 'MSTAR', 'Wrong training domain')
    fingerprints = {split: dataset_fingerprint(make_dataset(config, split)) for split in ('train', 'val')}
    for split, count in (('train', 2334), ('val', 413)):
        require(fingerprints[split] == meta['artifacts']['data_' + split], 'Training data changed')
        require(fingerprints[split]['count'] == fingerprints[split]['full_count'] == count,
                'Full train/val split required')
    steps = int(config['training']['max_steps'])
    require(steps == 200000 and meta['artifacts']['training_result']['steps'] == steps,
            'Full 200000-step training required')
    logs = [json.loads(line) for line in (run / 'logs/metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    validations = [row for row in logs if 'validation_loss' in row]
    require(validations and validations[-1]['step'] == steps, 'Final validation missing')
    best_loss = min(row['validation_loss'] for row in validations)
    checkpoint_records = {}
    for name in ('best', 'last'):
        path = run / 'checkpoints' / (name + '.pt')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        require(payload['format'] == 'advpur_diffusion_v1' and payload['method'] == 'diffpure'
                and payload['run_id'] == meta['run_id'] and payload['training_task'] == 'train_diffusion',
                'Checkpoint provenance differs')
        require(payload['data_fingerprint'] == fingerprints['train']
                and payload['validation_fingerprint'] == fingerprints['val']
                and payload['reference_fingerprint'] is None, 'Checkpoint data differs')
        require(payload['model_config'] == config['diffusion']['model'], 'Checkpoint architecture differs')
        require(math.isclose(payload['best_validation_loss'], best_loss), 'Best validation loss differs')
        require(name != 'last' or payload['step'] == steps, 'Last checkpoint incomplete')
        require(any(row['step'] == payload['step'] and math.isclose(row['validation_loss'], best_loss)
                    for row in validations) if name == 'best' else True, 'Best checkpoint selection differs')
        for key in ('state_dict', 'ema_state_dict'):
            require(payload[key] and all(torch.isfinite(t).all().item() for t in payload[key].values()),
                    'Non-finite model tensors')
        checkpoint_records[name] = {'path': str(path), 'sha256': file_hash(path), 'step': payload['step']}
        del payload
    # Strict loading exercises both architecture identity and the EMA state selected for inference.
    probe = copy.deepcopy(config)
    probe['diffusion']['checkpoint'] = checkpoint_records['best']['path']
    model, _, _ = load_diffusion(probe, 'cpu')
    del model
    report = {'status': 'passed', 'training_run': str(run), 'steps': steps,
              'best_validation_loss': best_loss, 'checkpoints': checkpoint_records,
              'fingerprints': fingerprints, 'validation_checks': len(validations)}
    atomic_json(destination / 'training_audit.json', report)
    return report


def execute(arguments, log, env):
    with log.open('w', encoding='utf-8') as stream:
        subprocess.run([sys.executable, '-X', 'utf8', *arguments], cwd=ROOT, env=env,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluate_config(config, name, destination, env, expected_count, transfer=False):
    validate_config(config)
    path = destination / (name + '.yaml')
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
    log = destination / (name + '.log')
    execute(['run.py', 'evaluate', '--config', str(path)], log, env)
    directories = [line[8:] for line in log.read_text(encoding='utf-8').splitlines() if line.startswith('RUN_DIR=')]
    require(len(directories) == 1, 'Missing unique evaluation run')
    run = resolve_path(directories[0])
    meta = read_json(run / 'metadata.json')
    summary = read_json(run / 'metrics/summary.json')
    require(meta['status'] == 'completed' and summary['count'] == expected_count, 'Incomplete evaluation')
    require(meta['artifacts']['data']['count'] == meta['artifacts']['data']['full_count'] == expected_count,
            'Limited evaluation refused')
    execute(['scripts/common/audit_evaluation_records.py', '--run', str(run)],
            destination / (name + '_records_audit.log'), env)
    if transfer:
        execute(['scripts/diffpure/audit_transfer_run.py', '--run', str(run)],
                destination / (name + '_transfer_audit.log'), env)
    return {'run': str(run), 'summary': summary, 'summary_sha256': file_hash(run / 'metrics/summary.json')}


def build_attack_source(config, split, destination, env, count):
    source = copy.deepcopy(config)
    source['method'] = 'shared'
    source['evaluation'].update(split=split, attack_source_run=None, save_adversarial_tensors=True,
                                save_samples=0)
    source['evaluation']['batch_size'] = max(16, int(source['evaluation']['batch_size']))
    source['reproduction'] = {'status': f'mstar_{split}_classifier_transfer_source'}
    result = evaluate_config(source, f'{split}_attack_source', destination, env, count)
    execute(['scripts/common/audit_saved_attacks.py', '--run', result['run'], '--device', 'cuda:0'],
            destination / f'{split}_attack_audit.log', env)
    return result


def paired_counts(source, purified, attacks):
    def rows(run):
        with (Path(run) / 'metrics/per_sample.csv').open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    baseline, defense = rows(source), rows(purified)
    require(len(baseline) == len(defense), 'Paired test sizes differ')
    require(all((a['sample_id'], a['label']) == (b['sample_id'], b['label'])
                for a, b in zip(baseline, defense)), 'Paired test sample identity differs')
    result = {}
    for name in ['clean', *attacks]:
        key = name + '_correct'
        counts = {'both_correct': 0, 'only_baseline_correct': 0,
                  'only_diffpure_correct': 0, 'both_wrong': 0}
        keys = {(True, True): 'both_correct', (True, False): 'only_baseline_correct',
                (False, True): 'only_diffpure_correct', (False, False): 'both_wrong'}
        for a, b in zip(baseline, defense):
            counts[keys[bool(int(a[key])), bool(int(b[key]))]] += 1
        result[name] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', required=True)
    parser.add_argument('--training-pid', type=int, default=0)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--evaluation-config', default='configs/experiments/diffpure/mstar_native_transfer_eval.yaml')
    args = parser.parse_args()
    torch.set_num_threads(2)
    training = resolve_path(args.training_run)
    template = load_config(args.evaluation_config)
    sampler = template['purification']['sampler']
    require(template['method'] == 'diffpure' and template['attacks']
            and all(case.get('target') == 'classifier' for case in template['attacks']),
            'The native comparison requires a DiffPure classifier-transfer configuration')
    destination = resolve_path('outputs/diffpure/pipelines') / datetime.now().strftime(f'native_{sampler}_%Y%m%d_%H%M%S_%f')
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, destination / 'pipeline_source.py')
    state = {'status': 'waiting_for_training', 'training_run': str(training), 'training_pid': args.training_pid,
             'gpu': args.gpu, 'started_at': datetime.now(timezone.utc).isoformat(),
             'protocol': {'sampler': sampler, 'strengths': [20, 40, 80, 120], 'prediction_repeats': 1,
                          'selection': 'max validation empirical_union_accuracy; tie clean_accuracy; tie lower noise_steps',
                          'val_count': 413, 'test_count': 2425, 'adaptive_attacks': False},
             'validation_runs': []}
    def save():
        atomic_json(destination / 'pipeline.json', state)
    save()
    print('PIPELINE_DIR=' + str(destination), flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, PYTHONUTF8='1')
    try:
        # Freeze the evaluation template now, before waiting hours for training.
        (destination / 'evaluation_template.yaml').write_text(
            yaml.safe_dump(template, allow_unicode=True, sort_keys=False), encoding='utf-8')
        state['evaluation_template_sha256'] = file_hash(destination / 'evaluation_template.yaml')
        save()
        if not args.audit_only:
            wait_training(args.training_pid, training)
        state['training_audit'] = audit_training(training, destination)
        if args.audit_only:
            state['status'] = 'audit_completed'
            return
        config = copy.deepcopy(template)
        config['diffusion']['checkpoint'] = state['training_audit']['checkpoints']['best']['path']
        config['device'] = 'cuda:0'
        config['evaluation']['split'] = 'val'
        # Build val attacks once on the frozen base classifier; every candidate reuses these exact pixels.
        state['status'] = 'building_validation_attacks'
        save()
        state['validation_attack_source'] = build_attack_source(config, 'val', destination, env, 413)
        save()
        config['evaluation']['attack_source_run'] = state['validation_attack_source']['run']
        for strength in state['protocol']['strengths']:
            state['status'] = 'validating_strength_' + str(strength)
            save()
            candidate = copy.deepcopy(config)
            candidate['purification'].update(noise_steps=strength, sampling_steps=strength)
            candidate['reproduction']['status'] = 'mstar_validation_strength_selection'
            result = evaluate_config(candidate, 'val_t' + str(strength), destination, env, 413, transfer=True)
            result['noise_steps'] = strength
            state['validation_runs'].append(result)
            save()
        winner = max(state['validation_runs'], key=lambda row: (row['summary']['empirical_union_accuracy'],
                     row['summary']['clean_accuracy'], -row['noise_steps']))
        state['selected_noise_steps'] = winner['noise_steps']
        state['selection_frozen_at'] = datetime.now(timezone.utc).isoformat()
        state['status'] = 'validation_selection_completed'
        save()
        final = copy.deepcopy(template)
        final['device'] = 'cuda:0'
        final['diffusion']['checkpoint'] = state['training_audit']['checkpoints']['best']['path']
        final['evaluation']['split'] = 'test'
        final['purification'].update(noise_steps=winner['noise_steps'], sampling_steps=winner['noise_steps'])
        final['reproduction']['validation_selection'] = {
            'report': str(destination / 'pipeline.json'), 'noise_steps': winner['noise_steps'],
            'criterion': state['protocol']['selection'], 'validation_run': winner['run']}
        source_run = final['evaluation'].get('attack_source_run')
        if not source_run:
            state['status'] = 'building_test_attacks'
            save()
            state['test_attack_source'] = build_attack_source(final, 'test', destination, env, 2425)
            source_run = state['test_attack_source']['run']
            final['evaluation']['attack_source_run'] = source_run
        state['status'] = 'evaluating_full_test'
        save()
        state['test_result'] = evaluate_config(final, 'test_selected', destination, env, 2425, transfer=True)
        require(file_hash(resolve_path(final['diffusion']['checkpoint'])) ==
                state['training_audit']['checkpoints']['best']['sha256'], 'Selected prior changed')
        result = state['test_result']['summary']
        lines = [f'# MSTAR 目标域 DiffPure-{sampler.upper()} 全量评估', '',
                 f'- 训练：`{training}`；200000步，EMA，train=2334、val=413。',
                 f'- 验证集选定净化强度：{winner["noise_steps"]}。',
                 '- 原生128×128单通道输入；每图一次随机预测；完整测试集2425张。',
                 '- 对抗图由基础分类器生成，两个流程使用同一批对抗图。', '',
                 '| 验证集净化时间步 | 干净准确率 | 攻击后准确率 | 干净及所列攻击均正确 |',
                 '| ---: | ---: | ---: | ---: |']
        for row in [dict(state['validation_attack_source'], noise_steps=0), *state['validation_runs']]:
            metrics = row['summary']
            attacked = ' / '.join(f'{a["accuracy"]:.2%}' for a in metrics['attacks'].values())
            lines.append(f'| {row["noise_steps"]} | {metrics["clean_accuracy"]:.2%} | {attacked} | '
                         f'{metrics["empirical_union_accuracy"]:.2%} |')
        after_counts = {'clean': result['clean_correct'],
                        **{name: attack['correct'] for name, attack in result['attacks'].items()}}
        if read_json(Path(source_run) / 'metadata.json')['method'] == 'shared':
            paired = paired_counts(source_run, state['test_result']['run'], result['attacks'])
            state['test_pair_counts'] = paired
            lines += ['', '| 测试输入 | 基础分类器 | 完整 DiffPure | 变化（百分点） |',
                      '| --- | ---: | ---: | ---: |']
            for name, pair in paired.items():
                before = pair['both_correct'] + pair['only_baseline_correct']
                after = pair['both_correct'] + pair['only_diffpure_correct']
                require(after == after_counts[name], 'Paired results differ from DiffPure summary')
                lines.append(f'| {name} | {before}/2425（{before/2425:.2%}） | '
                             f'{after}/2425（{after/2425:.2%}） | {(after-before)*100/2425:+.2f} |')
            lines.append('')
            for name, pair in paired.items():
                lines.append(f'- {name} 中，DiffPure 让 {pair["only_diffpure_correct"]} 张由错变对，'
                             f'{pair["only_baseline_correct"]} 张由对变错。')
        else:
            lines += ['', '| 测试输入 | 完整 DiffPure |', '| --- | ---: |']
            lines.extend(f'| {name} | {correct}/2425（{correct/2425:.2%}） |'
                         for name, correct in after_counts.items())
        lines += ['', f'- 对抗输入来源：`{source_run}`。',
                  f'- DiffPure 测试记录：`{state["test_result"]["run"]}`。', '']
        (destination / 'results.md').write_text('\n'.join(lines), encoding='utf-8')
        state['status'] = 'completed'
    except BaseException as error:
        state.update(status='failed', error=str(error))
        raise
    finally:
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
