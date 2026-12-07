"""Validation-only diagnostics for the scattering contrast objective."""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import csv
import json
from pathlib import Path
import statistics

import numpy as np
import torch
from torch.nn import functional as F

from ...common.artifacts import atomic_json, file_hash
from ...common.config import ROOT, load_config
from ...common.data import dataset_fingerprint, make_dataset
from ...common.models.classifier import load_classifier
from ...common.models.diffusion import load_diffusion
from ...methods.diffpure.asc_supervision import ASCTrainingDataset
from .bridge import bridge_noise
from .response import contrast_kernel, scatter_contrast_loss

TIMES = (0, 9, 29, 59, 89, 119)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def cosine(a, b):
    numerator = sum((x * y).sum() for x, y in zip(a, b))
    first = sum(x.square().sum() for x in a)
    second = sum(y.square().sum() for y in b)
    return float(numerator / (first * second).sqrt().clamp_min(1e-30))


def norm(values):
    return sum(value.square().sum() for value in values).sqrt()


def get_grad(value, parameters):
    grads = torch.autograd.grad(value.mean(), parameters, retain_graph=True, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g.detach() for p, g in zip(parameters, grads)]


def batch_values(dataset, indices, device):
    values = [dataset[index] for index in indices]
    return [torch.stack(items).to(device) for items in zip(*values)]


def frozen_trajectory(model, process, batch, timestep, seed):
    clean, observed, labels = batch
    clean, observed = clean * 2 - 1, observed * 2 - 1
    times = torch.full((len(clean),), timestep, dtype=torch.long, device=clean.device)
    generator = torch.Generator(device=clean.device).manual_seed(seed)
    gaussian = torch.randn(clean.shape, generator=generator, device=clean.device)
    target = bridge_noise(process, clean, observed, gaussian, times, 119)
    xt = process.q_sample(clean, times, noise=target)
    output = model(xt, times)
    restored = process._predict_xstart_from_eps(xt, times, output[:, :1])
    return clean, labels, times, target, xt, output, restored


def optimizer_effect(base, auxiliary, optimizer_state, weights=(0, 1, 10, 100)):
    """Counterfactual next AdamW update using saved moments without mutation."""
    group = optimizer_state['param_groups'][0]
    beta1, beta2 = group['betas']
    epsilon, lr = group['eps'], group['lr']
    assert not group.get('amsgrad') and not group['weight_decay']
    deltas = {}
    clip_factors = {}
    for weight in weights:
        grads = [g + weight * h for g, h in zip(base, auxiliary)]
        total = norm(grads)
        factor = min(1., 1. / (float(total) + 1e-6))
        clip_factors[weight] = factor
        deltas[weight] = []
        for ident, grad in zip(group['params'], grads):
            state = optimizer_state['state'][ident]
            step = float(state['step']) + 1
            m = state['exp_avg'].to(grad) * beta1 + grad * (factor * (1 - beta1))
            v = state['exp_avg_sq'].to(grad) * beta2 + grad.square() * (factor**2 * (1 - beta2))
            delta = (-lr / (1 - beta1**step)) * m / ((v / (1 - beta2**step)).sqrt() + epsilon)
            deltas[weight].append(delta)
    baseline_norm = float(norm(deltas[0]))
    result = {}
    for weight in weights[1:]:
        difference = [a - b for a, b in zip(deltas[weight], deltas[0])]
        result[f'weight_{weight}_update_relative_change'] = float(norm(difference)) / baseline_norm
        result[f'weight_{weight}_clip_factor'] = clip_factors[weight]
    return result


def parameter_distances(checkpoints):
    payloads = {name: torch.load(item['path'], map_location='cpu', weights_only=True)
                for name, item in checkpoints.items()}
    rows = {}
    for field in ('state_dict', 'ema_state_dict'):
        native, plain, supervised = [payloads[k][field] for k in ('native', 'bridge', 'bridge_asc')]
        squares = defaultdict(float)
        for key in plain:
            if not plain[key].is_floating_point():
                continue
            a, b, c = native[key].double(), plain[key].double(), supervised[key].double()
            squares['bridge_norm'] += float(b.square().sum())
            squares['bridge_minus_native'] += float((b - a).square().sum())
            squares['asc_minus_bridge'] += float((c - b).square().sum())
        values = {key: value**.5 for key, value in squares.items()}
        values['asc_difference_relative_to_bridge_finetune'] = (
            values['asc_minus_bridge'] / values['bridge_minus_native'])
        values['asc_difference_relative_to_weights'] = values['asc_minus_bridge'] / values['bridge_norm']
        rows[field] = values
    return rows


def training_summary(checkpoints):
    output = {}
    for key in ('bridge', 'bridge_asc'):
        run = Path(checkpoints[key]['run'])
        rows = [json.loads(line) for line in (run / 'logs/metrics.jsonl').read_text().splitlines()]
        train = [row for row in rows if 'loss' in row]
        groups = {}
        for name, part in [('first_1000', [r for r in train if r['step'] <= 1000]),
                           ('last_1000', [r for r in train if r['step'] > 9000]),
                           ('all', train)]:
            groups[name] = {metric: statistics.mean(row[metric] for row in part)
                            for metric in ('loss', 'diffusion_loss', 'grad_norm')}
            if key == 'bridge_asc':
                groups[name]['asc_loss'] = statistics.mean(row['asc_loss'] for row in part)
                groups[name]['asc_to_diffusion_loss'] = statistics.mean(
                    row['asc_loss'] / row['diffusion_loss'] for row in part)
        output[key] = groups
    return output


def label_diagnostics(original, dataset, png_manifest, classifier, device):
    png_root = png_manifest.parent
    png_records = {row['sample_id']: row for row in read(png_manifest)['records']}
    rows = []
    for start in range(0, len(original), 16):
        indices = list(range(start, min(start + 16, len(original))))
        clean, _, heat = batch_values(dataset, indices, device)
        targets = torch.tensor([original[index][1] for index in indices], device=device)
        png = torch.stack([torch.from_numpy(np.load(
            png_root / png_records[original.records[i]['output']]['output'], allow_pickle=False))
            for i in indices]).to(device)
        variable = clean.detach().requires_grad_()
        logits = classifier(variable)
        saliency = torch.autograd.grad(F.cross_entropy(logits, targets, reduction='sum'), variable)[0].abs()
        masks, png_masks = heat > .5, png > .5
        intersection = (masks & png_masks).flatten(1).sum(1)
        union = (masks | png_masks).flatten(1).sum(1).clamp_min(1)
        h, p = heat.flatten(1), png.flatten(1)
        correlation = F.cosine_similarity(h, p, dim=1)
        center_response = F.conv2d(clean, contrast_kernel(clean))
        for j, index in enumerate(indices):
            sal = saliency[j].flatten()
            rows.append({
                'sample_id': original.records[index]['output'], 'label': int(targets[j]),
                'heatmap_positive_pixel_fraction': float(masks[j].float().mean()),
                'effective_heatmap_pixels': float(h[j].sum().square() / h[j].square().sum()),
                'relax_png_support_iou': float(intersection[j] / union[j]),
                'relax_png_heatmap_cosine': float(correlation[j]),
                'relax_weighted_clean_intensity': float((heat[j] * clean[j]).sum() / heat[j].sum()),
                'image_mean_intensity': float(clean[j].mean()),
                'relax_saliency_enrichment': float((h[j] * sal).sum() / h[j].sum() / sal.mean()),
                'png_saliency_enrichment': float((p[j] * sal).sum() / p[j].sum() / sal.mean()),
                'relax_weighted_clean_contrast': float(
                    (heat[j, :, 2:-2, 2:-2] * center_response[j]).sum()
                    / heat[j, :, 2:-2, 2:-2].sum())})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    source = read(ROOT / 'outputs/diffpure/research_bridge_frequency_20261207/pipeline.json')
    checkpoints = {key: source['checkpoints'][key] for key in ('native', 'bridge', 'bridge_asc')}
    config = load_config(ROOT / 'configs/experiments/research/sar_structure/mstar_bridge_asc_train.yaml', [
        'paths.mstar=/root/datasets/mstar_soc_sqrt_v3',
        f'asc_training.labels={ROOT / "data/derived/diffpure/mstar_soc/asc_relax24"}',
        f'asc_training.adversarial_pairs={ROOT / "data/derived/diffpure/mstar_soc/bridge_pairs_20261207"}',
        f'diffusion.checkpoint={checkpoints["native"]["path"]}'])
    original = make_dataset(config, 'val')
    dataset = ASCTrainingDataset(original, config['asc_training'], 'benchmark', config['seed'])
    groups = defaultdict(list)
    for i, record in enumerate(original.records):
        groups[record['class']].append(i)
    balanced = [group[i] for i in range(4) for group in groups.values()]
    provenance = {
        'format': 'asc_supervision_diagnostics_v1', 'split': 'val',
        'data': dataset_fingerprint(original), 'objective': config['asc_training'],
        'times': TIMES, 'gradient_sample_count': len(balanced),
        'gradient_sample_ids': [original.records[i]['output'] for i in balanced],
        'checkpoints': checkpoints, 'torch': str(torch.__version__),
        'source_sha256': file_hash(Path(__file__)), 'status': 'running'}
    for row in checkpoints.values():
        assert file_hash(Path(row['path'])) == row['sha256']
    atomic_json(destination / 'diagnostics.json', provenance)
    classifier, _ = load_classifier('/root/models/mstar/mstar_resnet18_20261201_173015_best.pt',
                                   device, original.classes, expected_data=provenance['data'])
    print('label_and_saliency_diagnostics', flush=True)
    labels = label_diagnostics(original, dataset,
                              ROOT / 'data/derived/diffpure/mstar_soc/png_peaks24/manifest.json',
                              classifier, device)
    save_csv(destination / 'validation_label_diagnostics.csv', labels)
    provenance['label_summary'] = {key: statistics.mean(row[key] for row in labels)
                                   for key in labels[0] if key not in {'sample_id', 'label'}}
    provenance['training_logs'] = training_summary(checkpoints)
    provenance['parameter_distances'] = parameter_distances(checkpoints)
    del classifier
    print('gradients_and_reconstructions', flush=True)
    gradient_rows, reconstruction_rows = [], []
    for variant in ('native_ema', 'bridge_ema', 'bridge_asc_ema', 'bridge_raw', 'bridge_asc_raw'):
        name, weights = variant.rsplit('_', 1)
        cfg = copy.deepcopy(config)
        cfg['diffusion'].update(checkpoint=checkpoints[name]['path'], use_ema=(weights == 'ema'))
        model, process, _ = load_diffusion(cfg, device, trainable=True)
        model.eval()
        parameters = list(model.parameters())
        optimizer = None
        if name == 'bridge' and weights == 'raw':
            optimizer = torch.load(checkpoints[name]['path'], map_location='cpu',
                                   weights_only=True)['optimizer']
        for timestep in TIMES:
            for start in range(0, len(original), 16):
                indices = list(range(start, min(start + 16, len(original))))
                batch = batch_values(dataset, indices, device)
                with torch.no_grad():
                    clean, heat, times, target, xt, output, restored = frozen_trajectory(
                        model, process, batch, timestep, 12777 + start)
                    pred, clean01 = (restored + 1) / 2, (clean + 1) / 2
                    loss = scatter_contrast_loss(pred, clean01, heat)
                    uniform = scatter_contrast_loss(pred, clean01, torch.ones_like(heat))
                    contrast_eps = F.conv2d(output[:, :1] - target, contrast_kernel(target))
                    local_weights = heat[..., 2:-2, 2:-2]
                    weighted_eps = (contrast_eps.square() * local_weights).flatten(1).sum(1)
                    weighted_eps /= local_weights.flatten(1).sum(1)
                    alpha = float(process.alphas_cumprod[timestep])
                    torch.testing.assert_close(loss, weighted_eps * ((1-alpha)/alpha/4),
                                               rtol=1e-4, atol=1e-7)
                    for j, index in enumerate(indices):
                        reconstruction_rows.append({
                            'variant': variant, 'timestep': timestep,
                            'sample_id': original.records[index]['output'],
                            'asc_loss': float(loss[j]), 'uniform_contrast_loss': float(uniform[j]),
                            'epsilon_mse': float((output[j, :1] - target[j]).square().mean()),
                            'image_mse': float((pred[j] - clean01[j]).square().mean()),
                            'predicted_outside_01_fraction': float(((pred[j] < 0) | (pred[j] > 1)).float().mean())})
            if variant == 'bridge_asc_raw':
                continue
            for start in range(0, len(balanced), 4):
                indices = balanced[start:start + 4]
                batch = batch_values(dataset, indices, device)
                clean, heat, times, target, xt, output, restored = frozen_trajectory(
                    model, process, batch, timestep, 28999 + start)
                terms = process.training_losses(lambda *a, **k: output, clean, times, noise=target)
                pred, clean01 = (restored + 1) / 2, (clean + 1) / 2
                auxiliary = scatter_contrast_loss(pred, clean01, heat)
                base_grad = get_grad(terms['loss'], parameters)
                mse_grad = get_grad(terms['mse'], parameters)
                asc_grad = get_grad(auxiliary, parameters)
                base_norm, mse_norm, asc_norm = map(lambda x: float(norm(x)), (base_grad, mse_grad, asc_grad))
                output_base = torch.autograd.grad(terms['loss'].mean(), output, retain_graph=True)[0]
                output_asc = torch.autograd.grad(auxiliary.mean(), output, retain_graph=True)[0]
                row = {
                    'variant': variant, 'timestep': timestep, 'batch': start // 4,
                    'diffusion_loss': float(terms['loss'].mean()),
                    'mse_loss': float(terms['mse'].mean()), 'variance_loss': float(terms['vb'].mean()),
                    'asc_loss': float(auxiliary.mean()), 'base_gradient_norm': base_norm,
                    'mse_gradient_norm': mse_norm, 'asc_gradient_norm': asc_norm,
                    'asc_to_base_gradient_ratio': asc_norm / base_norm,
                    'asc_to_mse_gradient_ratio': asc_norm / mse_norm,
                    'asc_base_cosine': cosine(asc_grad, base_grad),
                    'asc_mse_cosine': cosine(asc_grad, mse_grad),
                    'base_epsilon_output_grad_norm': float(output_base[:, :1].norm()),
                    'base_variance_output_grad_norm': float(output_base[:, 1:].norm()),
                    'asc_epsilon_output_grad_norm': float(output_asc[:, :1].norm()),
                    'asc_variance_output_grad_norm': float(output_asc[:, 1:].norm())}
                if optimizer is not None and start == 0:
                    row.update(optimizer_effect(base_grad, asc_grad, optimizer))
                gradient_rows.append(row)
            print(variant, timestep, flush=True)
        save_csv(destination / 'gradient_diagnostics.csv', gradient_rows)
        save_csv(destination / 'one_step_reconstruction.csv', reconstruction_rows)
        del model, parameters, optimizer
        torch.cuda.empty_cache()
    provenance.update(status='completed', label_sample_count=len(labels),
                      gradient_batches=len(gradient_rows), reconstruction_rows=len(reconstruction_rows),
                      asc_epsilon_loss_identity_verified=True)
    atomic_json(destination / 'diagnostics.json', provenance)
    print('completed', flush=True)


if __name__ == '__main__':
    main()
