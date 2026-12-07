"""Collect matched VP-SDE outputs and grayscale scattering proxies on val.

Neither heatmap maxima nor output contrast peaks reconstruct complex RELAX
parameters. They are explicitly labeled grayscale proxies in the report.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from ...common.artifacts import atomic_json, file_hash
from ...common.config import ROOT, load_config, resolve_path
from ...common.data import dataset_fingerprint, make_dataset
from ...common.models.classifier import load_classifier
from ...methods.diffpure.asc_supervision import ASCTrainingDataset
from ...methods.factory import make_purifier
from .diagnose_supervision import batch_values
from .response import contrast_kernel, scatter_contrast_loss


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def heatmap_centers(heat):
    """Recover raster maxima, not original subpixel RELAX coordinates."""
    values = torch.as_tensor(heat)[None, None]
    maxima = (values == F.max_pool2d(values, 3, stride=1, padding=1)) & (values > .5)
    yy, xx = np.where(maxima[0, 0].numpy())
    order = sorted(range(len(xx)), key=lambda i: (-heat[yy[i], xx[i]], yy[i], xx[i]))
    kept = []
    for i in order:
        point = np.array([xx[i], yy[i]])
        if not kept or np.linalg.norm(np.array(kept) - point, axis=1).min() > 1.5:
            kept.append(point)
    return np.asarray(kept, dtype=np.float32).reshape(-1, 2)


def contrast_peaks(response, count=24):
    """Top positive contrast locations with radius-three nonmaximum suppression."""
    strength = response.copy()
    yy, xx = np.indices(strength.shape)
    result = []
    for _ in range(count):
        y, x = np.unravel_index(strength.argmax(), strength.shape)
        if strength[y, x] <= 0:
            break
        result.append((x + 2, y + 2))
        strength[(xx - x)**2 + (yy - y)**2 <= 9] = -np.inf
    return np.asarray(result, dtype=np.float32).reshape(-1, 2)


def peak_recall(reference, predicted, radius):
    """Maximum one-to-one matches within radius; denominator is reference count."""
    if not len(reference) or not len(predicted):
        return 0.
    distances = np.linalg.norm(reference[:, None] - predicted[None], axis=-1)
    # A large cost first maximizes feasible matches, then minimizes displacement.
    rows, columns = linear_sum_assignment(distances + (distances > radius) * 1e6)
    return float((distances[rows, columns] <= radius).sum() / len(reference))


def measure(images, clean, heat, labels, classifier, ids, variant):
    with torch.no_grad():
        response = F.conv2d(images, contrast_kernel(images))
        target = F.conv2d(clean, contrast_kernel(clean))
        weights = heat[..., 2:-2, 2:-2]
        energy = (target.square() * weights).flatten(1).sum(1) / weights.flatten(1).sum(1)
        mse = scatter_contrast_loss(images, clean, heat)
        numerator = (target * response * weights).flatten(1).sum(1)
        denominator = ((target.square() * weights).flatten(1).sum(1)
                       * (response.square() * weights).flatten(1).sum(1)).sqrt().clamp_min(1e-15)
        logits = classifier(images)
        predictions = logits.argmax(1)
        ce = F.cross_entropy(logits, labels, reduction='none')
    rows = []
    for j, sid in enumerate(ids):
        reference = heatmap_centers(heat[j, 0].cpu().numpy())
        peaks = contrast_peaks(response[j, 0].cpu().numpy())
        rows.append({'variant': variant, 'sample_id': sid, 'label': int(labels[j]),
                     'prediction': int(predictions[j]), 'correct': int(predictions[j] == labels[j]),
                     'classifier_ce': float(ce[j]), 'asc_mse': float(mse[j]),
                     'asc_nrmse': float((mse[j] / energy[j].clamp_min(1e-15)).sqrt()),
                     'response_cosine': float(numerator[j] / denominator[j]),
                     'reference_centers': len(reference),
                     'outside_01_fraction': float(((images[j] < 0) | (images[j] > 1)).float().mean()),
                     **{f'peak_recall_{radius}px': peak_recall(reference, peaks, radius)
                        for radius in (1, 2, 3, 5)}})
    return rows


def write_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/diffpure/asc_visual_20261207')
    args = parser.parse_args()
    destination = resolve_path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    arrays = destination / 'arrays'
    arrays.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    source = read(ROOT / 'outputs/diffpure/research_bridge_frequency_20261207/pipeline.json')
    strength = read(ROOT / 'outputs/diffpure/asc_diagnosis_20261207/strength_training.json')
    variants = [{'name': name + '_ema', 'checkpoint': source['checkpoints'][name], 'use_ema': True}
                for name in ('native', 'ordinary', 'bridge', 'bridge_asc', 'direct_pairs')]
    variants.extend({'name': f'weight_{item["weight"]}_{kind}', 'checkpoint': item, 'use_ema': kind == 'ema'}
                    for item in strength['models'] for kind in ('raw', 'ema'))
    config = load_config('configs/experiments/diffpure/mstar_asc_sde_eval.yaml', [
        'paths.mstar=/root/datasets/mstar_soc_sqrt_v3',
        'paths.base_classifier=/root/models/mstar/mstar_resnet18_20261201_173015_best.pt'])
    config['purification']['response_correction'] = None
    config['evaluation'].update(split='val', batch_size=32, standard_mstar_attack_run=None)
    original = make_dataset(config, 'val')
    settings = {'adversarial_pairs': str(ROOT / 'data/derived/diffpure/mstar_soc/bridge_pairs_20261207'),
                'labels': str(ROOT / 'data/derived/diffpure/mstar_soc/asc_relax24'),
                'epsilon': 8/255, 'label_mode': 'matched'}
    dataset = ASCTrainingDataset(original, settings, 'benchmark', 20261114)
    groups = [[i for i, record in enumerate(original.records) if record['class'] == name]
              for name in original.classes]
    indices = [group[i] for i in range(10) for group in groups]
    ids = [original.records[i]['output'] for i in indices]
    classifier, classifier_info = load_classifier(
        '/root/models/mstar/mstar_resnet18_20261201_173015_best.pt', device, original.classes,
        expected_data=dataset_fingerprint(original))
    old_path = destination / 'collection.json'
    previous = read(old_path) if old_path.exists() else None
    protocol = {'seed': 20261208, 'batch_size': 32, 'purification': config['purification'],
                'sample_ids': ids, 'classes': original.classes, 'data': dataset_fingerprint(original),
                'sources': dataset.fingerprint(), 'classifier': classifier_info, 'variants': variants,
                'source_sha256': file_hash(Path(__file__)),
                'cases': ['clean', 'saved_val_PGD10'],
                'scope': '100 balanced val; grayscale proxy metrics; fixed paired randomness; no retraining.'}
    if previous:
        assert previous['protocol'] == protocol, 'Existing collection uses a different protocol'
    report = {'status': 'running', 'protocol': protocol,
              'completed': previous['completed'] if previous else [],
              'artifacts': previous['artifacts'] if previous else {}}
    atomic_json(old_path, report)
    baseline_rows = []
    inputs = {'clean': [], 'observed': [], 'heatmap': [], 'labels': []}
    for start in range(0, 100, 32):
        subset = indices[start:start + 32]
        clean, observed, heat = batch_values(dataset, subset, device)
        labels = torch.tensor([original[i][1] for i in subset], device=device)
        for name, values in [('clean', clean), ('observed', observed), ('heatmap', heat), ('labels', labels)]:
            inputs[name].append(values.cpu().numpy())
        for variant, images in [('clean_reference', clean), ('attack_input', observed)]:
            baseline_rows.extend(measure(images, clean, heat, labels, classifier,
                                         ids[start:start + 32], variant))
    np.savez_compressed(arrays / 'inputs.npz', **{k: np.concatenate(v) for k, v in inputs.items()})
    write_rows(destination / 'input_metrics.csv', baseline_rows)
    for spec in variants:
        variant = spec['name']
        checkpoint = spec['checkpoint']
        if variant in report['completed']:
            for filename in (f'arrays/{variant}.npz', f'{variant}.csv'):
                assert file_hash(destination / filename) == report['artifacts'][filename]
            print('verified_existing', variant, flush=True)
            continue
        assert file_hash(Path(checkpoint['path'])) == checkpoint['sha256']
        cfg = copy.deepcopy(config)
        cfg['diffusion'].update(checkpoint=checkpoint['path'], use_ema=spec['use_ema'])
        purifier, _ = make_purifier(cfg, device)
        purifier.eval().requires_grad_(False)
        result, rows = {'clean': [], 'saved_val_PGD10': []}, []
        for start in range(0, 100, 32):
            subset = indices[start:start + 32]
            clean, observed, heat = batch_values(dataset, subset, device)
            labels = torch.tensor([original[i][1] for i in subset], device=device)
            for case, images in [('clean', clean), ('saved_val_PGD10', observed)]:
                seed = protocol['seed'] + start * 10 + (case != 'clean')
                generator = torch.Generator(device=device).manual_seed(seed)
                noise = torch.randn(images.shape, generator=generator, device=device)
                with torch.no_grad():
                    restored = purifier(images, noise=noise, brownian_entropy=seed)
                assert torch.isfinite(restored).all()
                result[case].append(restored.cpu().numpy())
                measured = measure(restored, clean, heat, labels, classifier, ids[start:start + 32], variant)
                for row in measured:
                    row['input_case'] = case
                rows.extend(measured)
                print(variant, start + len(subset), case, flush=True)
        np.savez_compressed(arrays / f'{variant}.npz', **{k: np.concatenate(v) for k, v in result.items()})
        write_rows(destination / f'{variant}.csv', rows)
        for filename in (f'arrays/{variant}.npz', f'{variant}.csv'):
            report['artifacts'][filename] = file_hash(destination / filename)
        report['completed'].append(variant)
        atomic_json(old_path, report)
        del purifier
        torch.cuda.empty_cache()
    report['artifacts']['arrays/inputs.npz'] = file_hash(arrays / 'inputs.npz')
    report['artifacts']['input_metrics.csv'] = file_hash(destination / 'input_metrics.csv')
    report['status'] = 'completed'
    atomic_json(old_path, report)
    print('completed', flush=True)


if __name__ == '__main__':
    main()
