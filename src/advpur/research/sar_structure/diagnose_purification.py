"""Paired validation trajectories and privileged local-contrast interventions.

The oracle intervention consumes clean validation targets. It is a mechanism
diagnostic and is never used as a deployable defence or a test-set metric.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from ...common.artifacts import atomic_json, file_hash
from ...common.config import ROOT, load_config
from ...common.data import dataset_fingerprint, make_dataset
from ...common.models.classifier import load_classifier
from ...methods.diffpure.asc_supervision import ASCTrainingDataset
from ...methods.factory import make_purifier
from .diagnose_supervision import batch_values
from .response import contrast_kernel, scatter_contrast_loss


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def oracle_correction(restored, clean, heatmap):
    kernel = contrast_kernel(clean)
    reference = F.conv2d(clean, kernel)
    weights = heatmap[..., 2:-2, 2:-2]
    for _ in range(8):
        residual = F.conv2d(restored, kernel) - reference
        restored = restored - .2 * F.conv_transpose2d(weights * residual, kernel)
    return restored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stage', choices=('original', 'strength'), required=True)
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    old = read(ROOT / 'outputs/diffpure/research_bridge_frequency_20261207/pipeline.json')
    config = load_config('configs/experiments/diffpure/mstar_asc_sde_eval.yaml', [
        'paths.mstar=/root/datasets/mstar_soc_sqrt_v3',
        'paths.base_classifier=/root/models/mstar/mstar_resnet18_20261201_173015_best.pt'])
    config['purification']['response_correction'] = None
    config['evaluation'].update(split='val', standard_mstar_attack_run=None)
    original = make_dataset(config, 'val')
    settings = {'adversarial_pairs': str(ROOT / 'data/derived/diffpure/mstar_soc/bridge_pairs_20261207'),
                'labels': str(ROOT / 'data/derived/diffpure/mstar_soc/asc_relax24'),
                'epsilon': 8 / 255, 'label_mode': 'matched'}
    dataset = ASCTrainingDataset(original, settings, 'benchmark', 20261114)
    classifier, classifier_info = load_classifier(
        '/root/models/mstar/mstar_resnet18_20261201_173015_best.pt', device, original.classes,
        expected_data=dataset_fingerprint(original))
    if args.stage == 'original':
        variants = [(key + '_ema', old['checkpoints'][key], True) for key in ('bridge', 'bridge_asc')]
        indices = list(range(len(original)))
    else:
        source = read(destination / 'strength_training.json')
        variants = [(f'weight_{model["weight"]}_{weights}', model, weights == 'ema')
                    for model in source['models'] for weights in ('raw', 'ema')]
        groups = [[i for i, row in enumerate(original.records) if row['class'] == name]
                  for name in original.classes]
        indices = [group[i] for i in range(10) for group in groups]
    sample_ids = [original.records[i]['output'] for i in indices]
    seed = 20261208
    report = {'format': 'asc_paired_validation_v1', 'status': 'running', 'split': 'val',
              'stage': args.stage, 'count': len(indices), 'sample_ids': sample_ids,
              'seed': seed, 'batch_size': 32, 'purification': config['purification'],
              'input_cases': ['clean', 'saved_val_PGD10_old_resnet18'],
              'classifier': classifier_info, 'models': [], 'source_sha256': file_hash(Path(__file__)),
              'scope': 'Validation mechanism diagnostic. Oracle correction uses privileged clean targets.'}
    atomic_json(destination / f'{args.stage}_validation.json', report)
    csv_path = destination / f'{args.stage}_validation.csv'
    rows = []
    for variant, checkpoint, use_ema in variants:
        assert file_hash(Path(checkpoint['path'])) == checkpoint['sha256']
        cfg = copy.deepcopy(config)
        cfg['diffusion'].update(checkpoint=checkpoint['path'], use_ema=use_ema)
        purifier, info = make_purifier(cfg, device)
        purifier.eval().requires_grad_(False)
        print(variant, flush=True)
        for start in range(0, len(indices), 32):
            subset = indices[start:start + 32]
            clean, observed, heat = batch_values(dataset, subset, device)
            labels = torch.tensor([original[i][1] for i in subset], device=device)
            for case, input_images in [('clean', clean), ('saved_val_PGD10', observed)]:
                draw_seed = seed + start * 10 + (case != 'clean')
                generator = torch.Generator(device=device).manual_seed(draw_seed)
                noise = torch.randn(input_images.shape, generator=generator, device=device)
                with torch.no_grad():
                    started = time.monotonic()
                    restored = purifier(input_images, noise=noise, brownian_entropy=draw_seed)
                    torch.cuda.synchronize()
                    duration = time.monotonic() - started
                    logits = classifier(restored)
                    loss = scatter_contrast_loss(restored, clean, heat)
                    uniform_loss = scatter_contrast_loss(restored, clean, torch.ones_like(heat))
                    image_mse = (restored - clean).square().flatten(1).mean(1)
                    ce = F.cross_entropy(logits, labels, reduction='none')
                if args.stage == 'original':
                    leaf = restored.detach().requires_grad_()
                    predicted = classifier(leaf)
                    local = scatter_contrast_loss(leaf, clean, heat)
                    local_grad = torch.autograd.grad(local.sum(), leaf, retain_graph=True)[0]
                    ce_grad = torch.autograd.grad(F.cross_entropy(predicted, labels, reduction='sum'), leaf)[0]
                    alignment = F.cosine_similarity(local_grad.flatten(1), ce_grad.flatten(1), dim=1)
                    with torch.no_grad():
                        oracle = oracle_correction(restored, clean, heat)
                        oracle_logits = classifier(oracle)
                        oracle_loss = scatter_contrast_loss(oracle, clean, heat)
                        oracle_ce = F.cross_entropy(oracle_logits, labels, reduction='none')
                for j, index in enumerate(subset):
                    row = {'variant': variant, 'sample_id': original.records[index]['output'],
                           'label': int(labels[j]), 'input_case': case,
                           'prediction': int(logits[j].argmax()), 'correct': int(logits[j].argmax() == labels[j]),
                           'asc_contrast_mse': float(loss[j]), 'uniform_contrast_mse': float(uniform_loss[j]),
                           'image_mse': float(image_mse[j]), 'classifier_ce': float(ce[j]),
                           'seconds_per_image': duration / len(subset)}
                    if args.stage == 'original':
                        row.update(local_vs_classification_gradient_cosine=float(alignment[j]),
                                   oracle_correct=int(oracle_logits[j].argmax() == labels[j]),
                                   oracle_asc_contrast_mse=float(oracle_loss[j]),
                                   oracle_classifier_ce=float(oracle_ce[j]))
                    rows.append(row)
                print(variant, start + len(subset), len(indices), case, flush=True)
        report['models'].append({'variant': variant, 'checkpoint': checkpoint, 'use_ema': use_ema, 'info': info})
        with csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        atomic_json(destination / f'{args.stage}_validation.json', report)
        del purifier
        torch.cuda.empty_cache()
    assert len(rows) == len(indices) * 2 * len(variants)
    report.update(status='completed', rows=len(rows), csv_sha256=file_hash(csv_path))
    atomic_json(destination / f'{args.stage}_validation.json', report)


if __name__ == '__main__':
    main()
