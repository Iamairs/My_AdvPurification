"""Replay diagnostic examples and render matched clean-reference comparisons."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import torch
import yaml

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import resolve_path
from .clean_reference import endpoint, reference_trajectory, roi_bounds
from .paired_study import batch, classifier, load_pairs, make_base, read, save_tensor
from .paired_trajectory import entrance_index, sample_drive
from .reference_evaluation import GROUPS, _metrics
from .reference_study import load_controls


NAMES = {'a0': 'A0 原桥接', 'a1': 'A1 限幅重建', 'a2': 'A2 固定参照', 'a3': 'A3 局部保真'}
RULES = (
    ('a1_clean_lost', 'A1 干净认对→认错', 'a1', 'a0', 'clean', 0, 1),
    ('a2_pgd_gained', 'A2 PGD 认错→认对', 'a2', 'a0', 'pgd', 1, 0),
    ('a2_pgd_lost', 'A2 PGD 认对→认错', 'a2', 'a0', 'pgd', 0, 1),
    ('a3_pgd_gained', 'A3 相对 A2 的 PGD 认错→认对', 'a3', 'a2', 'pgd', 1, 0),
    ('a3_pgd_lost', 'A3 相对 A2 的 PGD 认对→认错', 'a3', 'a2', 'pgd', 0, 1),
)


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select(root, seeds, ids):
    first = {}
    for sid in ids:
        first.setdefault(sid.split('/')[1], sid)
    selected, changes, lookups = {}, [], {}
    for seed in seeds:
        lookup = {g: {r['sample_id']: r for r in table(root / 'evaluation/diagnostic' / str(seed) / f'{g}.csv')}
                  for g in GROUPS}
        lookups[seed] = lookup
        for group in GROUPS:
            if list(lookup[group]) != ids:
                raise ValueError('Diagnostic CSV order changed')
        reasons = {sid: ['fixed_class_first'] for sid in first.values()}
        for key, title, group, ref, case, after, before in RULES:
            hits = [sid for sid in ids if int(lookup[group][sid][case + '_correct']) == after
                    and int(lookup[ref][sid][case + '_correct']) == before]
            if hits:
                reasons.setdefault(hits[0], []).append(key)
            for sid in hits:
                changes.append({'seed': seed, 'rule': key, 'description': title, 'sample_id': sid,
                                'reference': ref, 'group': group, 'case': case,
                                'true_class': sid.split('/')[1],
                                'reference_prediction': int(lookup[ref][sid][case + '_prediction']),
                                'prediction': int(lookup[group][sid][case + '_prediction']),
                                'selected_first': sid == hits[0]})
        selected[seed] = [{'sample_id': sid, 'reasons': reasons[sid]} for sid in ids if sid in reasons]
    return first, selected, changes, lookups


@torch.no_grad()
def collect(root, cache, device, selected, lookups, config, split, identity):
    base, _ = make_base(config, device)
    models, hashes = load_controls(config, base, root, identity['sha256'], device)
    data, pairs = load_pairs(config, 'val')
    clf, _ = classifier(config, data, device)
    clf.eval().requires_grad_(False)
    settings = config['research_clean_reference']
    indices = split['indices']['diagnostic']
    size = settings['eval_batch_size']
    binding = {'run': identity['sha256'], 'checkpoints': hashes, 'selected': selected,
               'script_sha256': file_hash(Path(__file__)), 'metric_atol': 2e-5}
    atomic_json(cache / 'selection.json', binding)
    for seed, items in selected.items():
        offsets = defaultdict(list)
        for item in items:
            position = split['ids']['diagnostic'].index(item['sample_id'])
            offsets[position // size * size].append(position % size)
        for offset, positions in offsets.items():
            path = cache / f'{seed}_{offset:05}.pt'
            bound = json_hash({**binding, 'seed': seed, 'offset': offset, 'positions': positions})
            if path.exists():
                saved = torch.load(path, map_location='cpu', weights_only=True)
                if saved['identity'] != bound:
                    raise ValueError('Visualization cache differs; use a new cache directory')
                print(f'reuse seed={seed} batch={offset}', flush=True)
                continue
            clean_full, adv_full, labels_full, ids_full = batch(pairs, indices[offset:offset + size], device)
            clean, adv, labels = (value[positions] for value in (clean_full, adv_full, labels_full))
            ids = [ids_full[i] for i in positions]
            images = {'input_clean': clean.cpu(), 'input_pgd': adv.cpu()}
            bounds = roi_bounds(clean.shape, settings['roi_size'], settings.get('roi_offset'))
            verification = []
            for number, (case, image) in enumerate((('clean', clean), ('pgd', adv))):
                # Preserve both RNG shape and model batch shape: CUDA convolution
                # kernels can otherwise change pixels despite matching predictions.
                full_drive = sample_drive(base, clean_full, seed + offset * 10 + number)
                full_image = clean_full if case == 'clean' else adv_full
                start = entrance_index(base, full_drive, settings['interval'])
                prefix, full_baseline = reference_trajectory(base, full_image, full_drive, start)
                baseline = full_baseline[positions]
                for group, (model, branch) in models.items():
                    full_output = (full_baseline if branch is None else
                                   endpoint(model, prefix, full_drive, start, full_image.shape))
                    output = full_output[positions]
                    measured = _metrics(output, clean, baseline, clf(full_output)[positions], labels, bounds, None)
                    for sid, row in zip(ids, measured):
                        expected = lookups[seed][group][sid]
                        error = max(abs(row[k] - float(expected[case + '_' + k]))
                                    for k in ('mse', 'roi_mse', 'rms_change', 'sobel', 'mean', 'spatial_std'))
                        if (row['prediction'] != int(expected[case + '_prediction'])
                                or row['correct'] != int(expected[case + '_correct']) or error > 2e-5):
                            raise ValueError(f'Replay differs for {seed}/{sid}/{group}/{case}: {error}')
                        verification.append({'seed': seed, 'sample_id': sid, 'group': group, 'case': case,
                                             'prediction_matches': True, 'max_metric_error': error})
                    images[group + '_' + case] = output.cpu()
                del full_drive, prefix, baseline, full_baseline, full_output
            pixel_checks = []
            if offset == 0:
                original = torch.load(root / 'evaluation/diagnostic' / str(seed) / 'examples.pt',
                                      map_location='cpu', weights_only=True)
                for i, sid in enumerate(ids):
                    if sid in original['ids']:
                        j = original['ids'].index(sid)
                        maximum = max(float((images[k][i] - original[k][j]).abs().max()) for k in images)
                        if maximum > 1e-5:
                            raise ValueError(f'Replay pixels differ from saved fixed examples: {maximum:.8g}')
                        pixel_checks.append({'sample_id': sid, 'max_pixel_error': maximum})
            save_tensor(path, {'identity': bound, 'ids': ids, 'images': images,
                               'verification': verification, 'pixel_checks': pixel_checks})
            print(f'replayed seed={seed} batch={offset} selected={len(ids)}', flush=True)


def show(ax, array, title, *, difference=False, limit=.08):
    panel = ax.imshow(array, cmap='coolwarm' if difference else 'gray',
                      vmin=-limit if difference else 0, vmax=limit if difference else 1,
                      interpolation='nearest')
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    return panel


def render(root, cache, output, selected, first, changes, lookups, classes, limit):
    font = next((n for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC')
                 if any(f.name == n for f in font_manager.fontManager.ttflist)), None)
    if font:
        plt.rcParams['font.sans-serif'] = [font]
    plt.rcParams['axes.unicode_minus'] = False
    binding = read(cache / 'selection.json')
    if binding['selected'] != {str(seed): items for seed, items in selected.items()}:
        raise ValueError('Cached visualization selection changed')
    images, verification, pixel_checks, sources = {}, [], [], []
    for path in sorted(cache.glob('*.pt')):
        seed = int(path.stem.split('_')[0])
        saved = torch.load(path, map_location='cpu', weights_only=True)
        offset = int(path.stem.split('_')[1])
        positions = [read(root / 'split.json')['ids']['diagnostic'].index(sid)
                     - offset for sid in saved['ids']]
        expected = json_hash({**binding, 'seed': seed, 'offset': offset, 'positions': positions})
        if saved['identity'] != expected:
            raise ValueError('Visualization tensor identity mismatch')
        for i, sid in enumerate(saved['ids']):
            images[seed, sid] = {k: v[i, 0].numpy() for k, v in saved['images'].items()}
        verification.extend(saved['verification'])
        pixel_checks.extend({'seed': seed, **v} for v in saved['pixel_checks'])
        sources.append({'path': path.as_posix(), 'sha256': file_hash(path)})
    if set(images) != {(seed, item['sample_id']) for seed, items in selected.items() for item in items}:
        raise ValueError('Cached images do not cover exactly the selected examples')
    metrics = []
    filenames = []
    error_cases = list(dict.fromkeys((row['seed'], row['sample_id'], row['case'])
                                    for row in changes if row['selected_first']))
    fig, axes = plt.subplots(len(error_cases), 5, figsize=(12, len(error_cases) * 2.4), squeeze=False)
    for row, (seed, sid, case) in enumerate(error_cases):
        arrays = images[seed, sid]
        show(axes[row, 0], arrays['input_' + case][32:96, 32:96],
             f'{sid.split("/")[1]} / {Path(sid).stem}\n{case} / seed={seed}')
        for col, group in enumerate(GROUPS, 1):
            record = lookups[seed][group][sid]
            correct = bool(int(record[case + '_correct']))
            show(axes[row, col], arrays[group + '_' + case][32:96, 32:96],
                 f'{NAMES[group]}\n{classes[int(record[case + "_prediction"])]} / '+('正确' if correct else '错误'))
            axes[row, col].title.set_color('#17713a' if correct else '#bb2525')
    fig.suptitle('按固定翻转条件取首例（按结果筛选，不能估计发生频率）\n统一中心64×64、灰度 [0,1]；绿字正确，红字错误', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(output / 'prediction_change_examples.png', dpi=145); plt.close(fig)
    filenames.append('prediction_change_examples.png')
    for seed, items in selected.items():
        for case in ('clean', 'pgd'):
            fig, axes = plt.subplots(len(first), 5, figsize=(12, len(first) * 2.1), squeeze=False)
            for row, (label, sid) in enumerate(first.items()):
                arrays = images[seed, sid]
                show(axes[row, 0], arrays['input_' + case], f'{label} / {Path(sid).stem}\n原始输入')
                for col, group in enumerate(GROUPS, 1):
                    r = lookups[seed][group][sid]
                    pred = classes[int(r[case + '_prediction'])]
                    show(axes[row, col], arrays[group + '_' + case],
                         f'{NAMES[group]}\n预测 {pred} / '+('正确' if int(r[case + '_correct']) else '错误'))
                    axes[row, col].add_patch(Rectangle((31.5, 31.5), 64, 64, fill=False,
                                                      edgecolor='#20d090', linewidth=.7))
            fig.suptitle(f'十类各取诊断顺序首张 | seed={seed} | {case} | 统一灰度 [0,1]', fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, .98))
            filename = f'fixed_classes_{case}_{seed}.png'
            fig.savefig(output / filename, dpi=140); plt.close(fig)
            filenames.append(filename)
        for item in items:
            sid = item['sample_id']; arrays = images[seed, sid]
            fig, axes = plt.subplots(4, 5, figsize=(13, 10), squeeze=False)
            for row, case in enumerate(('clean', 'pgd')):
                show(axes[row, 0], arrays['input_' + case][32:96, 32:96], f'{case} 输入 / 中心64×64')
                for col, group in enumerate(GROUPS, 1):
                    r = lookups[seed][group][sid]
                    pred = classes[int(r[case + '_prediction'])]
                    show(axes[row, col], arrays[group + '_' + case][32:96, 32:96],
                         f'{NAMES[group]} / {pred}\nMSE={float(r[case + "_mse"]):.5f}')
                axes[row + 2, 0].axis('off')
                axes[row + 2, 0].text(.05, .5, f'{case} 输出减 A0\n同一中心64×64\n红：增加，蓝：减少\n统一范围 ±{limit:g}',
                                           transform=axes[row + 2, 0].transAxes, fontsize=10)
                for col, group in enumerate(GROUPS, 1):
                    baseline = arrays['a0_' + case]; image = arrays[group + '_' + case]
                    diff = image - baseline; roi = diff[32:96, 32:96]
                    background = np.ones_like(diff, dtype=bool)
                    background[32:96, 32:96] = False
                    panel = show(axes[row + 2, col], roi,
                                 f'{group.upper()} − A0\n整图改动 RMS={float(np.sqrt(np.mean(diff**2))):.5f}',
                                 difference=True, limit=limit)
                    record = lookups[seed][group][sid]
                    metrics.append({'seed': seed, 'sample_id': sid, 'group': group, 'case': case,
                                    'prediction': int(record[case + '_prediction']),
                                    'correct': int(record[case + '_correct']),
                                    'mse': float(record[case + '_mse']), 'sobel': float(record[case + '_sobel']),
                                    'rms_change': float(np.sqrt(np.mean(diff**2))),
                                    'roi_rms_change': float(np.sqrt(np.mean(roi**2))),
                                    'outside_roi_rms_change': float(np.sqrt(np.mean(diff[background]**2))),
                                    'roi_std': float(image[32:96, 32:96].std()),
                                    'outside_01_fraction': float(((image < 0) | (image > 1)).mean()),
                                    'roi_difference_clipped_fraction': float((np.abs(roi) > limit).mean()),
                                    'roi_difference_max_abs': float(np.abs(roi).max())})
            fig.suptitle(f'{sid} | 真实 {sid.split("/")[1]} | seed={seed}\n'
                         '上两行统一灰度 [0,1]；下两行统一差异色标；数值为整图指标', fontsize=12)
            fig.tight_layout(rect=(0, .01, .94, .94))
            fig.colorbar(panel, cax=fig.add_axes((.95, .08, .012, .34)))
            filename = f'case_{seed}_{sid.split("/")[1]}_{Path(sid).stem}.png'
            fig.savefig(output / filename, dpi=145); plt.close(fig)
            filenames.append(filename)
    write_table(output / 'case_metrics.csv', metrics)
    write_table(output / 'all_prediction_changes.csv', changes)
    audit = {'selection': selected, 'fixed_class_first': first,
             'selection_rule': 'first diagnostic ID per class; first ID per seed and declared flip condition',
             'replay': 'original full batch and Gaussian/Brownian replayed before selecting displayed rows',
             'scope': 'diagnostic visual explanation only; no training, confirmation or test',
             'display': {'gray': [0, 1], 'difference': [-limit, limit], 'roi_yxyx': [32, 96, 32, 96]},
             'verification': verification, 'saved_example_pixel_checks': pixel_checks,
             'cache_sources': sources, 'source_identity_sha256': file_hash(root / 'run_identity.json'),
             'source_csvs': [{'path': p.relative_to(root).as_posix(), 'sha256': file_hash(p)}
                             for p in sorted((root / 'evaluation/diagnostic').glob('*/*.csv'))],
             'collector_sha256': binding['script_sha256'],
             'generator_sha256': file_hash(Path(__file__)),
             'max_metric_error': max(v['max_metric_error'] for v in verification),
             'classes': classes, 'artifacts': []}
    for name in filenames + ['case_metrics.csv', 'all_prediction_changes.csv']:
        audit['artifacts'].append({'path': name, 'sha256': file_hash(output / name)})
    atomic_json(output / 'visual_verification.json', audit)
    print(f'rendered {len(filenames)} figures; max metric error={audit["max_metric_error"]:.3g}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='outputs/diffpure/research_fixed_clean_reference/study_20261210')
    parser.add_argument('--cache', default='outputs/diffpure/research_fixed_clean_reference/visuals_20261211')
    parser.add_argument('--output', default='docs/research/sar_structure/figures/fixed_clean_reference_visuals_20261211')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--render-only', action='store_true')
    parser.add_argument('--difference-limit', type=float, default=.08)
    args = parser.parse_args()
    if args.difference_limit <= 0:
        parser.error('--difference-limit must be positive')
    root, cache, output = (resolve_path(v) for v in (args.root, args.cache, args.output))
    cache.mkdir(parents=True, exist_ok=True); output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    config = yaml.safe_load((root / 'config.resolved.yaml').read_text(encoding='utf-8'))
    split, identity = read(root / 'split.json'), read(root / 'run_identity.json')
    seeds = config['research_clean_reference']['seeds']
    first, selected, changes, lookups = select(root, seeds, split['ids']['diagnostic'])
    for name, digest in identity['frozen']['source'].items():
        if file_hash(resolve_path(name)) != digest:
            raise ValueError('Original experiment source changed: ' + name)
    if not args.render_only:
        device = torch.device(args.device)
        if device.type == 'cuda':
            torch.cuda.set_device(device)
        collect(root, cache, device, selected, lookups, config, split, identity)
    classes = sorted({sid.split('/')[1] for sid in split['ids']['diagnostic']})
    render(root, cache, output, selected, first, changes, lookups, classes, args.difference_limit)


if __name__ == '__main__':
    main()
