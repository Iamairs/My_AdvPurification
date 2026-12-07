"""Render and publish matched, multi-configuration scattering examples to Markdown."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch.nn import functional as F

from ...common.artifacts import atomic_json, file_hash
from ...common.config import ROOT, resolve_path
from .collect_visuals import contrast_peaks, heatmap_centers
from .response import contrast_kernel

NAMES = {'clean_reference': '干净参考', 'attack_input': 'PGD10 输入',
         'native_ema': '原生先验', 'ordinary_ema': '普通微调', 'bridge_ema': '配对桥接',
         'bridge_asc_ema': '桥接＋散射监督', 'direct_pairs_ema': '直接配对'}
for _weight in (0, 1, 10, 100):
    for _kind in ('raw', 'ema'):
        NAMES[f'weight_{_weight}_{_kind}'] = f'权重{_weight} / {_kind}'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def mean(part, key):
    return statistics.mean(float(row[key]) for row in part)


def response(image):
    tensor = torch.as_tensor(image)[None, None]
    return F.conv2d(tensor, contrast_kernel(tensor))[0, 0].numpy()


def full_response(image):
    result = np.full_like(image, np.nan)
    result[2:-2, 2:-2] = response(image)
    return result


def region(heat, size=48):
    mass = F.avg_pool2d(torch.as_tensor(heat)[None, None], size, stride=1)[0, 0]
    y, x = np.unravel_index(int(mass.argmax()), mass.shape)
    return int(x), int(y), size


def select_examples(ids, lookup):
    """Five error-change quantiles plus one other-class example, never manual picks."""
    before = lookup['bridge_ema', 'saved_val_PGD10']
    after = lookup['bridge_asc_ema', 'saved_val_PGD10']
    improvements = {sid: 1 - float(after[sid]['asc_mse']) / float(before[sid]['asc_mse']) for sid in ids}
    ordered = sorted(ids, key=lambda sid: (improvements[sid], sid))
    selected = []
    for quantile in (0, .25, .5, .75, 1):
        sid = ordered[round((len(ordered) - 1) * quantile)]
        selected.append({'sample_id': sid, 'reason': f'散射误差改善率第{quantile*100:g}百分位',
                         'asc_mse_reduction': improvements[sid]})
    used = {item['sample_id'] for item in selected}
    classes = {sid.split('/')[1] for sid in used}
    extra = next((sid for sid in ids if sid.split('/')[1] not in classes and sid not in used),
                 next(sid for sid in ids if sid not in used))
    selected.append({'sample_id': extra, 'reason': '清单顺序中的首个其他类别补充例',
                     'asc_mse_reduction': improvements[extra]})
    return selected


def sample_figure(path, sid, index, names, data, lookup, inputs, classes, case):
    clean = inputs['clean'][index, 0]
    heat = inputs['heatmap'][index, 0]
    reference = heatmap_centers(heat)
    x, y, size = region(heat)
    true_class = classes[int(inputs['labels'][index])]
    fig, axes = plt.subplots(3, len(names), figsize=(2.5*len(names), 7.8), squeeze=False)
    for column, name in enumerate(names):
        image = data[name][index, 0]
        record = lookup[name, case][sid]
        prediction = classes[int(record['prediction'])]
        correctness = '正确' if int(record['correct']) else '错误'
        axes[0, column].imshow(image, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axes[0, column].add_patch(Rectangle((x-.5, y-.5), size, size, fill=False,
                                           edgecolor='#2adf80', linewidth=.9))
        axes[0, column].set_title(f'{NAMES[name]}\n{prediction}（{correctness}）', fontsize=10)
        axes[1, column].imshow(image[y:y+size, x:x+size], cmap='gray', vmin=0, vmax=1,
                               interpolation='nearest', extent=(x-.5, x+size-.5, y+size-.5, y-.5))
        local = reference[(reference[:, 0] >= x) & (reference[:, 0] < x+size)
                          & (reference[:, 1] >= y) & (reference[:, 1] < y+size)]
        axes[1, column].scatter(local[:, 0], local[:, 1], s=30, facecolors='none',
                                edgecolors='#2adf80', linewidths=.9)
        peaks = contrast_peaks(response(image))
        peaks = peaks[(peaks[:, 0] >= x) & (peaks[:, 0] < x+size)
                      & (peaks[:, 1] >= y) & (peaks[:, 1] < y+size)]
        axes[1, column].scatter(peaks[:, 0], peaks[:, 1], s=19, c='#ff64d8', marker='x', linewidths=.8)
        heatmap = axes[2, column].imshow(full_response(image)[y:y+size, x:x+size],
                                        cmap='coolwarm', vmin=-.4, vmax=.4,
                                        interpolation='nearest')
        axes[2, column].set_xlabel(f'L={float(record["asc_mse"]):.5f}\n'
                                   f'R3={float(record["peak_recall_3px"])*100:.1f}%  '
                                   f'cos={float(record["response_cosine"]):.3f}', fontsize=9)
    for row, label in enumerate(('整图 [0,1]', '同一48×48局部', '局部对比响应')):
        axes[row, 0].set_ylabel(label, fontsize=11)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f'{sid} | 真实类别：{true_class} | '+('干净输入' if case == 'clean' else 'PGD10 输入'),
                 fontsize=13, y=.99)
    fig.subplots_adjust(left=.035, right=.97, top=.89, bottom=.105, hspace=.12, wspace=.06)
    color_ax = fig.add_axes((.976, .13, .007, .21))
    fig.colorbar(heatmap, cax=color_ax, ticks=[-.4, 0, .4])
    fig.savefig(path, dpi=145, facecolor='white')
    plt.close(fig)


def plot_changes(path, selected, ids, images, inputs):
    fig, axes = plt.subplots(len(selected), 4, figsize=(11, len(selected)*2.7), squeeze=False)
    for row, sample in enumerate(selected):
        index = ids.index(sample['sample_id'])
        clean, heat = inputs['clean'][index, 0], inputs['heatmap'][index, 0]
        base = images['bridge_ema']['saved_val_PGD10'][index, 0]
        asc = images['bridge_asc_ema']['saved_val_PGD10'][index, 0]
        zero = images['weight_0_raw']['saved_val_PGD10'][index, 0]
        strong = images['weight_100_raw']['saved_val_PGD10'][index, 0]
        axes[row, 0].imshow(clean, cmap='gray', vmin=0, vmax=1)
        centers = heatmap_centers(heat)
        axes[row, 0].scatter(centers[:, 0], centers[:, 1], s=13, facecolors='none',
                             edgecolors='#2adf80', linewidths=.65)
        delta = axes[row, 1].imshow(asc-base, cmap='coolwarm', vmin=-.02, vmax=.02)
        local_gain = np.full_like(clean, np.nan)
        ref = response(clean)
        local_gain[2:-2, 2:-2] = heat[2:-2, 2:-2] * ((response(base)-ref)**2 - (response(asc)-ref)**2)
        gain = axes[row, 2].imshow(local_gain, cmap='PiYG', vmin=-.005, vmax=.005)
        stronger = axes[row, 3].imshow(strong-zero, cmap='coolwarm', vmin=-.05, vmax=.05)
        axes[row, 0].set_ylabel(sample['sample_id'].replace('val/', ''), fontsize=8)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0], ['参考图＋标签位置', '桥接＋ASC 减 桥接\n色标±0.02',
                                   '加权误差改善\n绿色改善 / 紫色退化，±0.005',
                                   '权重100 raw 减 权重0 raw\n色标±0.05']):
        ax.set_title(title, fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, top=.94, bottom=.06, hspace=.1, wspace=.06)
    for column, mappable, ticks in [(1, delta, [-.02, 0, .02]), (2, gain, [-.005, 0, .005]),
                                     (3, stronger, [-.05, 0, .05])]:
        box = axes[-1, column].get_position()
        cax = fig.add_axes((box.x0, .025, box.width, .008))
        colorbar = fig.colorbar(mappable, cax=cax, orientation='horizontal', ticks=ticks)
        colorbar.ax.tick_params(labelsize=7, pad=2)
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def center_profiles(path, selected, ids, images, inputs):
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharey=True)
    for ax, sample in zip(axes.flat, selected):
        index = ids.index(sample['sample_id'])
        clean = inputs['clean'][index, 0]
        reference = heatmap_centers(inputs['heatmap'][index, 0]).astype(int)
        reference = reference[(reference >= 2).all(axis=1) & (reference < 126).all(axis=1)]
        reference_response = full_response(clean)[reference[:, 1], reference[:, 0]]
        order = np.argsort(-reference_response)
        reference = reference[order]
        curves = [('干净参考', clean, '#222222', '-'),
                  ('攻击输入', inputs['observed'][index, 0], '#999999', ':'),
                  ('桥接', images['bridge_ema']['saved_val_PGD10'][index, 0], '#3270bc', '-'),
                  ('桥接＋ASC', images['bridge_asc_ema']['saved_val_PGD10'][index, 0], '#169257', '--'),
                  ('权重100 raw', images['weight_100_raw']['saved_val_PGD10'][index, 0], '#db8c33', '-.')]
        for name, image, color, linestyle in curves:
            values = full_response(image)[reference[:, 1], reference[:, 0]]
            ax.plot(np.arange(1, len(reference)+1), values, label=name, color=color,
                     linestyle=linestyle, linewidth=1.4)
        ax.axhline(0, color='#cccccc', linewidth=.6)
        ax.set_title(sample['sample_id'], fontsize=10)
        ax.set_xlabel('参考中心序号（按干净局部对比度降序）', fontsize=9)
        ax.set_ylabel('局部对比响应', fontsize=10)
        ax.grid(alpha=.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=5)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=150, facecolor='white')
    plt.close(fig)


def overview(path, aggregate, variants, lookup, ids):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5))
    labels = [NAMES[v] for v in variants]
    y = np.arange(len(variants))
    for case, offset, color, label in [('clean', -.17, '#91b8d5', '干净输入'),
                                        ('saved_val_PGD10', .17, '#d59152', 'PGD10 输入')]:
        axes[0].barh(y+offset, [aggregate[v][case]['asc_mse'] for v in variants], height=.32,
                     color=color, label=label)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('真实标签加权局部对比 MSE（越低越好）')
    axes[0].legend()
    before, after = lookup['bridge_ema', 'saved_val_PGD10'], lookup['bridge_asc_ema', 'saved_val_PGD10']
    changes = np.array([100*(1-float(after[s]['asc_mse'])/float(before[s]['asc_mse'])) for s in ids])
    axes[1].hist(changes, bins=20, color='#578a7b', edgecolor='white')
    axes[1].axvline(0, color='#333333', linewidth=1)
    axes[1].set_xlabel('加入ASC后的逐图结构误差改善率（%）')
    axes[1].set_ylabel('图像数')
    axes[1].set_title(f'PGD10，100张验证图\n改善{int((changes>0).sum())}张 / 退化{int((changes<0).sum())}张')
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/diffpure/asc_visual_20261207')
    parser.add_argument('--report', default='docs/research/sar_structure/散射保留多配置可视化_2026-12-07.md')
    parser.add_argument('--font', default='/root/.cache/advpur_fonts/NotoSansCJKsc-Regular.otf')
    args = parser.parse_args()
    torch.set_num_threads(2)
    source, report_path = resolve_path(args.output), resolve_path(args.report)
    collection = json.loads((source / 'collection.json').read_text(encoding='utf-8'))
    assert collection['status'] == 'completed'
    for path, sha in collection['artifacts'].items():
        assert file_hash(source / path) == sha
    font = Path(args.font)
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus': False})
    figures = report_path.parent / 'figures/asc_retention_20261207'
    figures.mkdir(parents=True, exist_ok=True)
    protocol = collection['protocol']
    ids, classes = protocol['sample_ids'], protocol['classes']
    inputs = dict(np.load(source / 'arrays/inputs.npz', allow_pickle=False))
    variants = collection['completed']
    images = {v: dict(np.load(source / f'arrays/{v}.npz', allow_pickle=False)) for v in variants}
    lookup, aggregate, all_rows = {}, {}, []
    for variant in variants:
        part = rows(source / f'{variant}.csv')
        assert len(part) == 200
        assert all(math.isfinite(float(value)) for row in part for key, value in row.items()
                   if key not in {'variant', 'sample_id', 'input_case'})
        all_rows.extend(part)
        aggregate[variant] = {}
        for case in protocol['cases']:
            selected = [row for row in part if row['input_case'] == case]
            lookup[variant, case] = {row['sample_id']: row for row in selected}
            assert len(selected) == len(lookup[variant, case]) == 100
            assert set(lookup[variant, case]) == set(ids)
            aggregate[variant][case] = {'correct': sum(int(row['correct']) for row in selected),
                                      **{k: mean(selected, k) for k in ('asc_mse', 'asc_nrmse',
                                          'response_cosine', 'peak_recall_3px', 'outside_01_fraction')}}
    for variant in ('clean_reference', 'attack_input'):
        part = [row for row in rows(source / 'input_metrics.csv') if row['variant'] == variant]
        assert len(part) == 100
        aggregate[variant] = {'correct': sum(int(row['correct']) for row in part),
                              **{k: mean(part, k) for k in ('asc_mse', 'asc_nrmse',
                                  'response_cosine', 'peak_recall_3px', 'reference_centers')}}
        for case in protocol['cases']:
            lookup[variant, case] = {row['sample_id']: row for row in part}
    # Replay the previous short-training evaluation: avoid silently changing noise/batching.
    prior = rows(ROOT / 'outputs/diffpure/asc_diagnosis_20261207/strength_validation.csv')
    max_mse_discrepancy = 0.
    for row in prior:
        current = lookup[row['variant'], row['input_case']][row['sample_id']]
        assert current['prediction'] == row['prediction']
        discrepancy = abs(float(current['asc_mse']) - float(row['asc_contrast_mse']))
        max_mse_discrepancy = max(max_mse_discrepancy, discrepancy)
        assert discrepancy < 1e-7
    selected = select_examples(ids, lookup)
    overview(figures / 'overview.png', aggregate, variants, lookup, ids)
    plot_changes(figures / 'changes.png', selected, ids, images, inputs)
    center_profiles(figures / 'center_profiles.png', selected, ids, images, inputs)
    panels = [('methods', ['native_ema', 'ordinary_ema', 'bridge_ema', 'bridge_asc_ema', 'direct_pairs_ema']),
              ('raw', [f'weight_{w}_raw' for w in (0, 1, 10, 100)]),
              ('ema', [f'weight_{w}_ema' for w in (0, 1, 10, 100)])]
    for i, sample in enumerate(selected, 1):
        sid = sample['sample_id']
        index = ids.index(sid)
        sample['roi'] = region(inputs['heatmap'][index, 0])
        for group, names in panels:
            data = {'clean_reference': inputs['clean'], 'attack_input': inputs['observed'],
                    **{name: images[name]['saved_val_PGD10'] for name in names}}
            sample_figure(figures / f'sample_{i:02d}_{group}.png', sid, index,
                          ['clean_reference', 'attack_input'] + names, data, lookup, inputs,
                          classes, 'saved_val_PGD10')
        print('rendered', i, sid, flush=True)
    # Also show clean-input purification for the middle-ranked example.
    middle = selected[2]
    sid = middle['sample_id']
    index = ids.index(sid)
    names = panels[0][1]
    data = {'clean_reference': inputs['clean'], **{name: images[name]['clean'] for name in names}}
    sample_figure(figures / 'clean_input_methods.png', sid, index, ['clean_reference']+names,
                  data, lookup, inputs, classes, 'clean')
    with (figures / 'per_sample_metrics.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        # Preserve the published checksum across Git's text line normalization.
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_rows)
    exported = {'scope': protocol['scope'], 'protocol': protocol, 'summary': aggregate,
                'examples': selected, 'prior_strength_max_mse_difference': max_mse_discrepancy,
                'source_sha256': file_hash(Path(__file__)), 'font_sha256': file_hash(font),
                'images': {p.name: file_hash(p) for p in figures.glob('*.png')},
                'metrics_sha256': file_hash(figures / 'per_sample_metrics.csv')}
    atomic_json(figures / 'summary.json', exported)
    write_report(report_path, aggregate, selected, lookup, ids, protocol)


def write_report(path, summary, selected, lookup, ids, protocol):
    link = 'figures/asc_retention_20261207'
    before, after = summary['bridge_ema']['saved_val_PGD10'], summary['bridge_asc_ema']['saved_val_PGD10']
    reductions = [1-float(lookup['bridge_asc_ema', 'saved_val_PGD10'][s]['asc_mse'])
                  / float(lookup['bridge_ema', 'saved_val_PGD10'][s]['asc_mse']) for s in ids]
    text = f'''# 散射保留情况：13种配置的真实样例（2026-12-07）

**模型输出保留了部分参考散射位置附近的灰度亮点结构，但当前散射监督的额外作用较小。现有证据支持学到了弱的局部对比偏好，尚不足以证明学到了可泛化的完整物理散射特征。**

本报告展示真实模型输出，不使用生成式绘图或干净参考修正。输入为MSTAR v3的128×128单通道平方根幅度灰度表示。13种配置统一使用VP-SDE、噪声时刻120、batch32、固定随机种子20261208、每输入一次预测、同一12月1日ResNet-18。对每个批次、每种输入显式固定高斯噪声和Brownian entropy。验证集每类按清单取前10张，共100张。攻击输入为旧分类器生成的离线PGD10、8/255，不是正式test的PGD20或AutoAttack。没有新增训练。

## 怎样读“散射保留”

- 绿色空心圆：干净复数原片的RELAX拟合结果经热图栅格化后恢复的参考位置，精度约为像素级；热图可能合并近邻点，数量不强制等于24。它们是拟合参考，不是真实物理中心的人工标注。
- 品红叉号：当前灰度图中对比度最高的至多24个正响应位置，采用3像素抑制半径。它们是灰度亮点代理，不能称为从净化图重新提取的RELAX中心。
- L：真实RELAX热图加权的局部对比MSE，越低越好。所有定量指标均使用原始浮点输出，不做裁剪。
- R3：输出灰度亮点与参考位置在3像素内的一对一匹配召回。它受亮点选择、热图栅格化、密集参考点、3像素抑制半径和阈值影响；干净参考自身也未必达到100%，因此不能把它直接当作物理散射特征保留率，只作校准后的辅助观察。
- cos：参考与输出的热图加权局部对比响应余弦，越接近1越相似。亮点位置相似不代表响应强度、相位或类别特征都恢复。

所有整图和局部放大固定灰度范围[0,1]，不逐图拉伸。绿色框为依据干净热图质量最大位置选择的同一个48×48窗口。第三行展示同一局部的对比响应，固定色标[-0.4,0.4]，超出此范围时颜色饱和。原VP-SDE输出不裁剪，灰度图中超出[0,1]的值也会饱和；实际超范围比例保存在逐图CSV中。

多列组合图保留高分辨率，请点击图片查看原尺寸，尤其是参考中心标记、预测类别和底部指标。

## 100张验证图的整体结果

下表每项先给干净输入，再给PGD10输入。五组现成模型均使用EMA；权重对照来自上一轮共同桥接初始化、固定训练2000步的诊断模型，raw与EMA分别展示，训练来源不同，不能将其混为同预算正式排名。

| 配置 | 正确数（干净/PGD） | L（干净/PGD） | cos（干净/PGD） | R3（干净/PGD） |
| --- | ---: | ---: | ---: | ---: |
'''
    for name in [spec['name'] for spec in protocol['variants']]:
        a, b = summary[name]['clean'], summary[name]['saved_val_PGD10']
        text += (f'| {NAMES[name]} | {a["correct"]}/{b["correct"]} | {a["asc_mse"]:.6f}/{b["asc_mse"]:.6f} | '
                 f'{a["response_cosine"]:.3f}/{b["response_cosine"]:.3f} | '
                 f'{a["peak_recall_3px"]*100:.1f}%/{b["peak_recall_3px"]*100:.1f}% |\n')
    ref, attack = summary['clean_reference'], summary['attack_input']
    text += (f'\n未净化参考：干净图正确{ref["correct"]}/100、R3={ref["peak_recall_3px"]*100:.1f}%；'
             f'攻击图正确{attack["correct"]}/100、L={attack["asc_mse"]:.6f}、R3={attack["peak_recall_3px"]*100:.1f}%。'
             f'干净标签的栅格参考中心平均数量为{ref["reference_centers"]:.2f}。\n\n'
             f'桥接＋ASC相对桥接，PGD图的平均L改善{(1-after["asc_mse"]/before["asc_mse"])*100:.3f}%，'
             f'正确数{before["correct"]}→{after["correct"]}；逐图L改善{sum(r>0 for r in reductions)}张，'
             f'退化{sum(r<0 for r in reductions)}张。平均值改善不等于每张图改善。'
             f'两组响应余弦为{before["response_cosine"]:.4f}→{after["response_cosine"]:.4f}，'
             f'归一化均方根误差为{before["asc_nrmse"]:.4f}→{after["asc_nrmse"]:.4f}。'
             '后者以干净参考的加权响应均方根归一化，不能将1减该值解释为物理保留率。\n\n'
             f'![整体误差与逐图变化]({link}/overview.png)\n\n')
    text += '''## “真的学到了吗”的证据边界

当前目标只是在参考散射位置附近恢复局部对比。此前梯度核验确认监督进入网络，四档权重干预也改变了输出；这证明监督影响了训练，但不能区分学到物理散射信息还是一般的亮点重建偏好。不能把“有梯度”或“损失下降”等同于“学到了独立散射表征”。已有完整413张验证中，加入监督后的最终SDE对比MSE仅改善约0.25%，正式2425张测试中三种输入均正确的计数为桥接1582、桥接＋ASC1580，尚无额外分类收益。

本报告的原生先验和无散射标签组也能产生相似目标亮点。因此“净化图里有散射状亮点”本身无法证明散射标签带来了增量知识。当前没有预测中心坐标或复散射系数的输出，也没有对净化图缺失的相位作恢复验证。要宣称物理散射特征被学到，还需要独立位置/幅度任务、普通亮点与打乱标签对照，以及跨种子、跨条件验证。

另一个反例是权重100 raw：相对权重0 raw，PGD图的L下降约3.36%，响应余弦由.602升至.618，但R3从27.2%降至21.2%。几个灰度代理并不一致，降低当前损失不能直接证明中心位置保留更好。R3也不是物理真值，亮点排名和抑制规则会影响它；应把此现象当作需要独立位置监督验证的线索，而不是物理中心丢失的定论。

本轮未净化攻击输入与干净参考的局部响应很相似，但仍存在分类错误；净化虽然提高攻击后正确数，同时也明显改变了局部响应。不能把这种变化全部视作恢复，也不能只按图像是否更像原图判断攻击是否去除。更完整的梯度、权重和特权干预证据见[散射监督诊断](散射监督诊断_2026-12-07.md)。

## 同一色标下的差异

第二列是桥接＋ASC减桥接，色标固定±0.02；第三列是参考热图加权平方误差的逐位置改善，绿色表示改善、紫色表示退化，色标±0.005；第四列是权重100 raw减权重0 raw，色标±0.05。差异图使用比整图更窄的色标，只用于看清小改动，不表示整图出现同等幅度的大变化。

'''
    text += (f'![各例差异图]({link}/changes.png)\n\n'
             '## 参考中心处的响应曲线\n\n'
             '在同一批参考位置上读取局部对比响应，按每张干净图的响应降序排列。'
             '这能直观看到响应幅度的改变，以及桥接与桥接＋ASC的差距；曲线不是复散射振幅。'
             '各子图共享纵轴。六例中桥接与桥接＋ASC曲线大多重合；一些参考位置在净化后由正响应变为负响应。'
             '这说明参考位置的局部响应没有被逐点忠实恢复，不能只凭整图中仍有白亮目标就判断散射保留良好。\n\n'
             f'![参考中心响应曲线]({link}/center_profiles.png)\n\n## 六组直观样例\n\n')
    text += '样例按桥接＋ASC相对桥接的PGD结构误差改善率，取第0、25、50、75、100百分位，再取清单中首个其他类别样本。没有人工替换不利样例，也不以图像美观或分类是否正确挑选。每例的三张图使用完全相同的输入、参考位置和放大窗口。\n\n'
    for i, sample in enumerate(selected, 1):
        sid = sample['sample_id']
        a, b = lookup['bridge_ema', 'saved_val_PGD10'][sid], lookup['bridge_asc_ema', 'saved_val_PGD10'][sid]
        text += (f'### 样例{i}：{sid}\n\n{sample["reason"]}。加入ASC后的L改善率为'
                 f'{sample["asc_mse_reduction"]*100:+.3f}%；L：{float(a["asc_mse"]):.6f}→{float(b["asc_mse"]):.6f}，'
                 f'R3：{float(a["peak_recall_3px"])*100:.1f}%→{float(b["peak_recall_3px"])*100:.1f}%。\n\n'
                 f'现成模型对照：\n\n![样例{i}五种模型]({link}/sample_{i:02d}_methods.png)\n\n'
                 f'短训练权重对照，原参数：\n\n![样例{i}原参数权重]({link}/sample_{i:02d}_raw.png)\n\n'
                 f'同组权重的EMA：\n\n![样例{i}EMA权重]({link}/sample_{i:02d}_ema.png)\n\n')
    text += (f'## 干净输入补充\n\n对结构变化中位样例 `{selected[2]["sample_id"]}`，'
             f'直接净化干净输入的效果如下。此图使用干净输入对应的固定噪声，不能与攻击输入图逐像素直接作差。\n\n'
             f'![干净输入模型对照]({link}/clean_input_methods.png)\n\n'
             '## 产物与复现\n\n'
             f'- [逐图指标CSV]({link}/per_sample_metrics.csv)：13配置×2输入×100张，共2600行。\n'
             f'- [汇总、模型哈希与样例清单]({link}/summary.json)：配置、数据指纹、随机驱动、图像哈希和ROI。\n'
             '- 本机原始浮点输出：`outputs/diffpure/asc_visual_20261207/arrays/`。未将模型、输入缓存或浮点输出提交Git。\n'
             '- 八组短训练模型的预测与上一轮验证逐张核对，局部MSE差值小于1e-7，保证没有悄悄更换分批或随机输入。\n\n'
             '项目根目录执行（字体参数指定可用的中文字体）：\n\n'
             '```bash\nPYTHONPATH=src python -m advpur.research.sar_structure.collect_visuals\n'
             'PYTHONPATH=src python -m advpur.research.sar_structure.plot_visuals --font /path/to/chinese-font.otf\n```\n')
    path.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
