"""Identity-bound fixed-transfer evaluation and archival for clean preservation."""
from __future__ import annotations

import csv
import gc
import itertools
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import ROOT
from ...common.data import make_dataset, dataset_fingerprint
from ...common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from ...common.models.classifier import load_classifier
from .clean_preservation import load_system, records_write

GROUPS = ('d0', 'd1', 'b0', 'b1')
SEEDS = (20261114, 20261208)
CASES = ('clean', 'pgd', 'aa')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def aggregate(rows):
    if not rows or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate evaluation IDs')
    return {'count': len(rows),
            'correct': {case: sum(r[case + '_correct'] for r in rows) for case in (*CASES, 'joint')},
            'mse': {case: float(np.mean([r[case + '_mse'] for r in rows])) for case in CASES},
            'original_correct': sum(r['original_correct'] for r in rows),
            'clean_flips': sum(r['original_correct'] and not r['clean_correct'] for r in rows),
            'clean_rescues': sum(not r['original_correct'] and r['clean_correct'] for r in rows)}


def evaluate_test(config, root, group, seed, device, lock_path):
    data = make_dataset(config, 'test', full=True)
    fingerprint = dataset_fingerprint(data)
    clf, classifier_info = load_classifier(config['paths']['base_classifier'], device, data.classes,
                                           expected_data=fingerprint, settings=config['classifier'])
    protocol = read(lock_path)
    model_path = root / 'training' / group / 'last.pt'
    if file_hash(model_path) != protocol['models'][group]['sha256']:
        raise ValueError('Test checkpoint differs from the locked last-step EMA')
    _, purifier, process, model_info = load_system(config, model_path, device)
    cache = MstarStandardAttackInputs(config['evaluation']['standard_mstar_attack_run'],
                                     data, config['attacks'], classifier_info)
    if [case['algorithm'] for case in config['attacks']] != ['pgd', 'autoattack']:
        raise ValueError('Expected locked PGD20/AutoAttack case order')
    sources = {str(p.relative_to(ROOT)): file_hash(p) for p in [
        Path(__file__), Path(__file__).with_name('clean_preservation.py'),
        ROOT / 'src/advpur/methods/diffpure/sde.py']}
    identity = {'protocol_sha256': file_hash(lock_path), 'data': fingerprint,
                'model': model_info, 'classifier': classifier_info, 'cache': cache.provenance,
                'source': sources, 'seed': seed, 'group': group, 'batch_size': 32,
                'randomness': 'seed+batch_start; identical Gaussian/Brownian drive across models and clean/PGD/AA inputs'}
    signature = json_hash(identity)
    folder = root / 'test_evaluation' / group
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f'test_{seed}.json'
    csv_path = destination.with_suffix('.csv')
    if destination.exists():
        old = read(destination)
        if old['signature'] != signature or old['csv_sha256'] != file_hash(csv_path):
            raise ValueError('Completed test identity or CSV changed')
        return {key: old[key] for key in ('count', 'correct', 'clean_flips', 'clean_rescues', 'seconds')}
    journal = folder / f'test_{seed}_batches'
    journal.mkdir(exist_ok=True)
    rows = []
    began = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    for start in range(0, len(data), 32):
        ids = [data.records[i]['output'] for i in range(start, min(start + 32, len(data)))]
        path = journal / f'{start:05}.json'
        if path.exists():
            previous = read(path)
            if previous['signature'] != signature or [r['sample_id'] for r in previous['rows']] != ids:
                raise ValueError('Test batch identity changed')
            rows.extend(previous['rows'])
            continue
        batch_started = time.monotonic()
        items = [data[i] for i in range(start, min(start + 32, len(data)))]
        clean = torch.stack([r[0] for r in items]).to(device)
        labels = torch.tensor([r[1] for r in items], device=device)
        inputs = {'clean': clean}
        for name, case in zip(('pgd', 'aa'), config['attacks']):
            inputs[name] = cache.batch(case['name'], clean, labels, ids)
        drive_seed = seed + start
        noise = torch.randn(clean.shape, device=device, dtype=clean.dtype,
                            generator=torch.Generator(device=device).manual_seed(drive_seed))
        case_results = {}
        timing = {}
        with torch.no_grad():
            original = clf(clean).argmax(1).tolist()
            for case, image in inputs.items():
                torch.cuda.synchronize(device)
                tick = time.monotonic()
                output = purifier(image, noise=noise, brownian_entropy=drive_seed)
                logits = clf(output)
                if not torch.isfinite(output).all() or not torch.isfinite(logits).all():
                    raise FloatingPointError('Nonfinite formal evaluation output')
                predictions = logits.argmax(1).tolist()
                mse = (output - clean).square().flatten(1).mean(1).tolist()
                others = logits.clone()
                others.scatter_(1, labels[:, None], -torch.inf)
                margins = (logits.gather(1, labels[:, None]).squeeze(1) - others.amax(1)).tolist()
                case_results[case] = (predictions, mse, margins)
                torch.cuda.synchronize(device)
                timing[case] = time.monotonic() - tick
        new = []
        for i, sid in enumerate(ids):
            label = int(labels[i])
            row = {'sample_id': sid, 'seed': seed, 'label': label,
                   'original_prediction': original[i], 'original_correct': int(original[i] == label)}
            for case, (predictions, mse, margins) in case_results.items():
                row.update({case + '_prediction': predictions[i], case + '_correct': int(predictions[i] == label),
                            case + '_mse': mse[i], case + '_margin': margins[i]})
            row['joint_correct'] = int(all(row[c + '_correct'] for c in CASES))
            new.append(row)
        atomic_json(path, {'signature': signature, 'rows': new, 'seconds': time.monotonic() - batch_started,
                           'timing': timing, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device)})
        rows.extend(new)
        atomic_json(root / 'formal_test_progress.json', {'group': group, 'seed': seed, 'completed': len(rows),
                                                       'total': len(data), 'updated_at': time.time()})
        print(f'test {group} seed={seed} {len(rows)}/{len(data)}', flush=True)
        del output, logits, inputs, clean, labels, noise
        gc.collect()
    if [r['sample_id'] for r in rows] != [r['output'] for r in data.records] or len(rows) != 2425:
        raise ValueError('Expected every test sample once, in manifest order')
    records_write(csv_path, rows)
    batches = [read(p) for p in sorted(journal.glob('*.json'))]
    result = {'status': 'completed', 'signature': signature, 'identity': identity, **aggregate(rows),
              'seconds': sum(b['seconds'] for b in batches), 'current_session_seconds': time.monotonic() - began,
              'timing': {c: sum(b['timing'][c] for b in batches) for c in CASES},
              'peak_allocated_bytes': max(b['peak_allocated_bytes'] for b in batches),
              'csv_sha256': file_hash(csv_path), 'scope': 'fixed classifier transfer inputs; single stochastic prediction'}
    atomic_json(destination, result)
    del clf, purifier, process, cache
    gc.collect()
    torch.cuda.empty_cache()
    return {key: result[key] for key in ('count', 'correct', 'clean_flips', 'clean_rescues', 'seconds')}


def paired_comparison(left, right, case, repetitions=2000):
    arrays = []
    per_seed = []
    shared_ids = None
    for seed in SEEDS:
        lmap, rmap = left[seed], right[seed]
        ids = sorted(lmap)
        if lmap.keys() != rmap.keys() or (shared_ids is not None and shared_ids != ids):
            raise ValueError('Paired bootstrap requires the same IDs across models and seeds')
        shared_ids = ids
        delta = np.array([lmap[k][case + '_correct'] - rmap[k][case + '_correct'] for k in ids], dtype=float)
        per_seed.append({'seed': seed, 'count': len(ids), 'gains': int((delta > 0).sum()),
                         'losses': int((delta < 0).sum()), 'accuracy_delta': float(delta.mean())})
        arrays.append(delta)
    changes = np.mean(arrays, axis=0)
    rng = np.random.default_rng(20261208)
    estimates = [float(changes[rng.integers(len(changes), size=len(changes))].mean()) for _ in range(repetitions)]
    return {'per_seed': per_seed, 'mean_accuracy_delta': float(changes.mean()),
            'sample_paired_bootstrap95': np.quantile(estimates, [.025, .975]).tolist(),
            'bootstrap_unit': 'sample ID retaining both fixed inference seeds; no voting'}


def archive_results(root, config, screening, confirmation):
    destination = ROOT / 'docs/research/sar_structure/figures/clean_preservation_20261209'
    destination.mkdir(parents=True, exist_ok=True)
    reports, all_rows = {}, {}
    for group in GROUPS:
        reports[group], all_rows[group] = {}, {}
        for seed in SEEDS:
            source = root / 'test_evaluation' / group / f'test_{seed}.json'
            report = read(source)
            csv_path = source.with_suffix('.csv')
            if report['status'] != 'completed' or report['count'] != 2425 or file_hash(csv_path) != report['csv_sha256']:
                raise ValueError('Cannot archive incomplete or changed test outputs')
            with csv_path.open(encoding='utf-8-sig', newline='') as stream:
                rows = [{k: int(v) if k.endswith('_correct') else v for k, v in r.items()} for r in csv.DictReader(stream)]
            all_rows[group][seed] = {r['sample_id']: r for r in rows}
            reports[group][seed] = report
            shutil.copy2(csv_path, destination / f'{group}_test_{seed}.csv')
    comparisons = []
    for model, base in (('d1', 'd0'), ('b1', 'b0'), ('d0', 'b0'), ('d1', 'b1')):
        for case in (*CASES, 'joint'):
            comparisons.append({'model': model, 'reference': base, 'case': case,
                                **paired_comparison(all_rows[model], all_rows[base], case)})
    atomic_json(root / 'test_paired_comparisons.json', comparisons)
    atomic_json(destination / 'paired_comparisons.json', comparisons)
    atomic_json(destination / 'test_summary.json', reports)
    # Preserve validation data and resource identities without copying model tensors or images in raw npz format.
    for part in ('screen_diagnostic', 'screen_confirmation', 'formal_confirmation'):
        for group in GROUPS:
            for seed in SEEDS:
                name = 'diagnostic' if part == 'screen_diagnostic' else 'confirmation'
                source = root / part / group / f'{name}_{seed}.csv'
                shutil.copy2(source, destination / f'{part}_{group}_{seed}.csv')
        plot = root / part / 'clean_error_trajectories.png'
        if plot.exists():
            shutil.copy2(plot, destination / f'{part}_trajectories.png')
    protocol = read(root / 'test_protocol.lock.json')
    model_versions = {m: read(root / 'training' / m / 'metadata.json') for m in GROUPS}
    metadata = {'protocol': protocol, 'training': model_versions, 'screening': screening,
                'screen_confirmation': read(root / 'screen_confirmation_review.json'),
                'formal_confirmation': confirmation,
                'conditional_stage_c': 'Not triggered: the present classification/image-MSE evidence does not establish independent target-region or feature deterioration. Feature-distillation efficacy remains untested.',
                'scope': 'A/B hypothesis evaluation in MSTAR; no adaptive white-box conclusion'}
    atomic_json(destination / 'provenance.json', metadata)
    lines = ['# 干净图误改匹配对照结果（2026-12-09）', '',
             '本轮完成阶段 A 冻结诊断、四组 2,000 步筛选、筛选模型复核、四组统一 10,000 步匹配训练、锁定设置复核及完整 test。', '',
             'MSTAR v3：train 2,334、val 413（诊断 274、复核 139）、test 2,425。四组从同一 native EMA 出发，训练种子 20261114、FP32 AdamW、学习率 1e-5、EMA .9999、主/辅槽权重 .75/.25。共同末步 EMA 为主口径。', '',
             'D0/D1 为直接配对，B0/B1 为桥接；D1/B1 用零扰动配对替换辅助槽。训练和验证扰动是旧分类器 PGD10；test 使用 12 月 1 日 ResNet-18 的固定 PGD20/标准 AutoAttack 缓存，预算均为输入 [0,1] 空间的 8/255。结果是固定迁移输入的净化表现，不能解释为自适应白盒鲁棒率。', '',
             '推理沿用 VP-SDE120、dt=.001、batch32、不改变输出域；模型、输入与两个预设种子之间显式匹配高斯和 Brownian 驱动。每种子为单次随机预测，均值不代表投票。', '',
             '| 组别 | 推理种子 | 干净正确/2425 | PGD20正确/2425 | AA正确/2425 | 三项均正确/2425 | 原图正确分母 | 干净翻错 | 原错救回 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for group in GROUPS:
        for seed in SEEDS:
            r = reports[group][seed]
            lines.append(f"| {group} | {seed} | {r['correct']['clean']} | {r['correct']['pgd']} | {r['correct']['aa']} | {r['correct']['joint']} | {r['original_correct']} | {r['clean_flips']} | {r['clean_rescues']} |")
        averages = {c: np.mean([reports[group][s]['correct'][c] / 2425 * 100 for s in SEEDS]) for c in (*CASES, 'joint')}
        lines.append(f"| {group} | 两种子均值 | {averages['clean']:.2f}% | {averages['pgd']:.2f}% | {averages['aa']:.2f}% | {averages['joint']:.2f}% | — | — | — |")
    lines += ['', '## 配对差异与解释', '',
              '| 比较 | 输入 | 两种子平均准确率变化（百分点） | 样本配对bootstrap95%（百分点） |',
              '| --- | --- | ---: | --- |']
    for row in comparisons:
        lo, hi = row['sample_paired_bootstrap95']
        lines.append(f"| {row['model']} − {row['reference']} | {row['case']} | {row['mean_accuracy_delta'] * 100:+.3f} | [{lo * 100:+.3f}, {hi * 100:+.3f}] |")
    supported = confirmation['supported_candidates']
    lines += ['', f"10,000 步复核满足预设条件的组别：{', '.join(supported) if supported else '无'}。门槛为两个种子均减少原图正确样本的翻错，且 PGD10 下降不超过 1 个百分点。",
              '同一 139 张复核集在预先固定的 2,000 与 10,000 步检查，期间不据复核结果调参；这不是两份独立复核数据。所有四组均进入预先锁定的 test，test 不参与模型/预算选择。', '']
    for model, base in (('d1', 'd0'), ('b1', 'b0')):
        clean_improved = all(reports[model][s]['clean_flips'] < reports[base][s]['clean_flips'] for s in SEEDS)
        attacks_preserved = all(reports[model][s]['correct'][c] >= reports[base][s]['correct'][c] - .01 * 2425
                                for s in SEEDS for c in ('pgd', 'aa'))
        mse_improved = all(reports[model][s]['mse']['clean'] < reports[base][s]['mse']['clean'] for s in SEEDS)
        lines.append(f'{model} 相对 {base}：两种子干净翻错均减少={clean_improved}；PGD20/AA下降均不超过1个百分点={attacks_preserved}；干净整图MSE均降低={mse_improved}。')
    lines += ['', 'bootstrap 以样本 ID 重采样并保留同一 ID 的两个种子记录，2,000 次，固定种子20261208。逐种子新增/丢失数保存在配对汇总；没有将重复预测当投票。若区间包含零，不声称稳定分类增益。', '',
              '## 图像误差、耗时与资源', '',
              '| 组别 | 种子 | 干净MSE | PGD20 MSE | AA MSE | 评估墙钟秒 | 峰值分配MiB |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for group, seed in itertools.product(GROUPS, SEEDS):
        r = reports[group][seed]
        lines.append(f"| {group} | {seed} | {r['mse']['clean']:.7f} | {r['mse']['pgd']:.7f} | {r['mse']['aa']:.7f} | {r['seconds']:.1f} | {r['peak_allocated_bytes'] / 2**20:.1f} |")
    lines += ['', '阶段 A 的估计 x0 用于定位，最终分类读取真正的净化输出。整图像素误差与分类变化不能证明特定物理散射结构被破坏或保留。阶段 C 是条件性研究线：本轮没有独立目标区/特征退化证据满足其启动条件，未开展 FDDP 式蒸馏，也不对其效果下结论。', '',
              f'本机完整产物：`{root.relative_to(ROOT).as_posix()}/`。检查点、训练缓存和原浮点样例留在本机。',
              '版本化证据位于 [归档目录](figures/clean_preservation_20261209/)：解析协议、模型/数据/攻击缓存哈希、训练元信息、验证与test逐图CSV、配对bootstrap和轨迹图。']
    report_path = ROOT / 'docs/research/sar_structure/干净图误改结果_2026-12-09.md'
    report_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (root / 'results.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    log = ROOT / 'docs/research/sar_structure/实验记录.md'
    marker = '<!-- clean_preservation_20261209_completed -->'
    content = log.read_text(encoding='utf-8')
    if marker not in content:
        content += '\n\n' + marker + '\n\n## 2026-12-09　干净图误改 A/B 全阶段完成\n\n'
        content += '四组10,000步末步EMA、两推理种子、每组每种子2425张固定迁移test均已完成；复核、逐图分母、checkpoint与CSV哈希通过核验。'
        content += '完整结果、配对计数、置信区间、图像误差、适用范围与阶段C启动条件见[归档报告](干净图误改结果_2026-12-09.md)。\n'
        log.write_text(content, encoding='utf-8')
    atomic_json(destination / 'files.json', {str(p.relative_to(destination)): file_hash(p)
                                            for p in destination.rglob('*') if p.is_file() and p.name != 'files.json'})
    return {'report': str(report_path), 'archive': str(destination), 'test_evaluations': 8}
