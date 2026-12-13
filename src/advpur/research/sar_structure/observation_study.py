"""Validation screening for fixed-reference local brightness-order correction."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch

from ...common.artifacts import atomic_json, file_hash
from ...common.config import ROOT, load_config, resolve_path
from ...common.data import PairedDataset, dataset_fingerprint, make_dataset
from ...common.models.classifier import load_classifier
from ...common.models.diffusion import DiffusionPurifier, load_diffusion
from .observation_constraints import ObservationConstraintPurifier, certified_bounds, relation_coefficients


def select_indices(dataset, per_class):
    selected = []
    for label, name in enumerate(dataset.classes):
        group = [i for i, record in enumerate(dataset.records) if record['class'] == name]
        selected.extend(group[:per_class])
    return selected


def relation_stats(output, observed, epsilon=8 / 255):
    _, lower, upper = certified_bounds(observed, epsilon)
    _, contrasts = relation_coefficients(output)
    determined = (lower > 0) | (upper < 0)
    violation = ((lower > 0) & (contrasts < lower - 1e-6)) | ((upper < 0) & (contrasts > upper + 1e-6))
    flip = ((lower > 0) & (contrasts <= 0)) | ((upper < 0) & (contrasts >= 0))
    below_bound_same_sign = ((lower > 0) & (contrasts > 0) & (contrasts < lower - 1e-6)) | (
        (upper < 0) & (contrasts < 0) & (contrasts > upper + 1e-6))
    total = determined.flatten(1).sum(1)
    return torch.stack((total, flip.flatten(1).sum(1), violation.flatten(1).sum(1),
                        below_bound_same_sign.flatten(1).sum(1)), 1)


def metrics(output, clean, observed, classifier, label):
    _, lower, upper = certified_bounds(observed, 8 / 255)
    _, contrasts = relation_coefficients(output)
    _, target = relation_coefficients(clean)
    mask = (lower > 0) | (upper < 0)
    error = (contrasts-target).square()
    counts = relation_stats(output, observed)
    pred = classifier(output).argmax(1)
    values = {
        'prediction': pred, 'correct': (pred == label).long(),
        'mse_to_clean': (output-clean).square().flatten(1).mean(1),
        'mse_to_observation': (output-observed).square().flatten(1).mean(1),
        'certified_relation_count': counts[:, 0], 'flip_count': counts[:, 1],
        'certified_relation_violation_count': counts[:, 2],
        'correct_sign_below_bound_count': counts[:, 3],
        'certified_contrast_mse': (error*mask).flatten(1).sum(1)/mask.flatten(1).sum(1).clamp_min(1),
        'free_contrast_mse': (error*~mask).flatten(1).sum(1)/(~mask).flatten(1).sum(1).clamp_min(1),
        'mean_abs_edit': (output-observed).abs().flatten(1).mean(1),
    }
    lists = {k: v.cpu().tolist() for k, v in values.items()}
    return [{k: v[i] for k, v in lists.items()} for i in range(len(output))]


def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(rows):
    summaries = []
    for level in sorted({r['noise_level'] for r in rows}):
        for seed in sorted({r['seed'] for r in rows}):
            for case in ('clean', 'pgd10'):
                base = {r['sample_id']: r for r in rows if r['noise_level'] == level
                        and r['seed'] == seed and r['input'] == case and r['group'] == 'ordinary'}
                for name in sorted({r['group'] for r in rows}):
                    subset = [r for r in rows if r['noise_level'] == level and r['seed'] == seed
                              and r['input'] == case and r['group'] == name]
                    if not subset:
                        continue
                    total = sum(r['certified_relation_count'] for r in subset)
                    summaries.append(dict(noise_level=level, seed=seed, input=case, group=name,
                        count=len(subset), correct=sum(r['correct'] for r in subset),
                        rescued=sum(r['correct'] and not base[r['sample_id']]['correct'] for r in subset),
                        ruined=sum(not r['correct'] and base[r['sample_id']]['correct'] for r in subset),
                        relations=total, flip_rate=sum(r['flip_count'] for r in subset)/max(1, total),
                        violation_rate=sum(r['certified_relation_violation_count'] for r in subset)/max(1, total),
                        mse_to_clean=sum(r['mse_to_clean'] for r in subset)/len(subset),
                        paired_output_mse=sum(r['paired_output_mse'] for r in subset)/len(subset),
                        seconds_per_image=sum(r['seconds'] for r in subset)/len(subset)))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/research/sar_structure/mstar_observation_constraints.yaml')
    parser.add_argument('--output', default='outputs/diffpure/research_observation_constraints/2026-12-13/screening')
    parser.add_argument('--per-class', type=int, default=2, help='Class-balanced validation pilot.')
    parser.add_argument('--all-validation', action='store_true', help='Evaluate exactly all 413 validation images.')
    parser.add_argument('--set', action='append', default=[])
    args = parser.parse_args()

    torch.set_num_threads(2)
    config = load_config(args.config, overrides=args.set)
    device = torch.device(config['device'])
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('This study must run on the selected CUDA device')
    if device.index is not None:
        torch.cuda.set_device(device)
    prior = resolve_path(config['diffusion']['checkpoint'])
    expected_prior_hash = config['research_observation_constraints']['checkpoint_sha256']
    actual_prior_hash = file_hash(prior)
    if actual_prior_hash != expected_prior_hash:
        raise ValueError(f'Prior hash mismatch: {actual_prior_hash}')

    dataset = make_dataset(config, 'val', full=True)
    if len(dataset) != 413:
        raise ValueError(f'Expected all 413 MSTAR validation images, got {len(dataset)}')
    pairs = PairedDataset(dataset, config['research_observation_constraints']['pairs'])
    if pairs.manifest.get('role') != 'adversarial' or file_hash(pairs.root / 'manifest.json') != config['research_observation_constraints']['pairs_manifest_sha256']:
        raise ValueError('PGD10 paired cache identity differs from the locked manifest')
    if pairs.manifest['recipe']['attack'].get('steps') != 10 or abs(pairs.manifest['recipe']['attack'].get('epsilon') - 8 / 255) > 1e-9:
        raise ValueError('Expected archived PGD10 L-infinity 8/255 validation pairs')
    classifier, classifier_info = load_classifier(config['paths']['base_classifier'], device, dataset.classes,
        expected_data=dataset_fingerprint(dataset), settings=config['classifier'])
    model, process, diffusion_info = load_diffusion(config, device)
    model.requires_grad_(False).eval()
    sampling = config['purification']
    base = DiffusionPurifier(model, process, config['diffusion']['model'], sampling).eval()
    variants = {
        'ordinary': base,
        'final_minimum': ObservationConstraintPurifier(model, process, config['diffusion']['model'], sampling,
                                                       constraint='final'),
        'each_step_minimum': ObservationConstraintPurifier(model, process, config['diffusion']['model'], sampling,
                                                            constraint='step'),
        'each_step_copy': ObservationConstraintPurifier(model, process, config['diffusion']['model'], sampling,
                                                         constraint='copy'),
    }
    if args.per_class < 1:
        raise ValueError('per-class must be positive')
    indices = list(range(len(dataset))) if args.all_validation else select_indices(dataset, args.per_class)
    destination = resolve_path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    output_csv = destination / 'validation_screening.csv'
    if (destination / 'run.json').exists():
        raise FileExistsError('Output already exists; use a new run directory to preserve provenance')
    rows = []
    run = {
        'status': 'running', 'scope': 'full validation screening; no test samples read' if args.all_validation
        else 'validation class-balanced pilot; no test samples read',
        'count': len(indices), 'full_validation_count': len(dataset), 'per_class': args.per_class,
        'device': str(device), 'gpu_name': torch.cuda.get_device_name(device),
        'config': config, 'config_sha256': file_hash(resolve_path(args.config)),
        'prior': {'path': str(prior), 'sha256': actual_prior_hash, 'load_info': diffusion_info},
        'classifier': classifier_info, 'pair_manifest_sha256': file_hash(pairs.root / 'manifest.json'),
        'groups': list(variants), 'samples': [dataset.records[i]['output'] for i in indices],
        'seeds': config['research_observation_constraints']['seeds'],
        'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'source_sha256': {p: file_hash(ROOT / p) for p in (
            'src/advpur/research/sar_structure/observation_study.py',
            'src/advpur/research/sar_structure/observation_constraints.py',
            'src/advpur/common/models/diffusion.py')},
        'dataset': dataset_fingerprint(dataset),
        'roundoff_tolerance': 1e-6, 'nominal_model_calls': sampling['sampling_steps'],
        'torch': torch.__version__, 'batch_size': config['research_observation_constraints']['batch_size'],
    }
    atomic_json(destination / 'run.json', run)
    batch_size = int(config['research_observation_constraints']['batch_size'])
    for start in range(0, len(indices), batch_size):
        subset = [pairs[i] for i in indices[start:start+batch_size]]
        clean = torch.stack([r[0] for r in subset]).to(device)
        observed = torch.stack([r[1] for r in subset]).to(device)
        labels = torch.tensor([r[2] for r in subset], device=device)
        sample_ids = [r[3] for r in subset]
        if (clean-observed).abs().max() > 8/255+2e-6:
            raise ValueError('PGD cache exceeds the certified threat budget')
        for noise_level in config['research_observation_constraints']['noise_levels']:
            for seed in config['research_observation_constraints']['seeds']:
                outputs = {}
                for input_name, image in (('clean', clean), ('pgd10', observed)):
                    # Reinitialize identically for every group; eta=0 makes DDIM's only randomness the shared start.
                    for name, purifier in variants.items():
                        purifier.noise_steps = int(noise_level)
                        purifier.steps = int(sampling['sampling_steps'])
                        trace = []
                        def capture(before, corrected, clipped, reference):
                            trace.append(torch.stack([relation_stats(v, reference) for v in
                                                      (before, corrected, clipped)], dim=1))
                        # Use the same identity telemetry hook for ordinary sampling.
                        if name == 'ordinary':
                            purifier = ObservationConstraintPurifier(model, process, config['diffusion']['model'],
                                {**sampling, 'noise_steps': int(noise_level)}, constraint='none')
                        purifier.telemetry = capture
                        actual_calls = []
                        handle = model.register_forward_hook(lambda *_: actual_calls.append(1))
                        started = time.monotonic()
                        draw_seed = int(seed) + start * 1009
                        torch.cuda.manual_seed(draw_seed)
                        with torch.inference_mode():
                            try:
                                result = purifier(image)
                            finally:
                                handle.remove()
                            if not torch.isfinite(result).all():
                                raise ValueError('Non-finite purified output')
                            torch.cuda.synchronize(device)
                            duration = time.monotonic() - started
                            score = metrics(result, clean, image, classifier, labels)
                            telemetry = torch.stack(trace).cpu()  # [step,batch,stage,count]
                            outputs[(input_name, name)] = result.detach()
                            paired_mse = ((result-outputs.get(('clean', name), result)).square()
                                          .flatten(1).mean(1).cpu().tolist())
                        if len(actual_calls) != sampling['sampling_steps']:
                            raise ValueError('Unexpected model call count')
                        for j, sid in enumerate(sample_ids):
                            sample_trace = telemetry[:, j]
                            rows.append({'sample_id': sid, 'label': int(labels[j]), 'noise_level': noise_level,
                                'seed': seed, 'draw_seed': draw_seed, 'input': input_name, 'group': name, 'nfe': len(actual_calls),
                                'seconds': duration/len(image), 'paired_output_mse': paired_mse[j], **score[j],
                                'middle_before_flip_count': int(sample_trace[len(trace)//2, 0, 1]),
                                'first_before_flip_count': int(sample_trace[0, 0, 1]),
                                'last_before_flip_count': int(sample_trace[-1, 0, 1]),
                                'steps_before_flips': int(sample_trace[:, 0, 1].sum()),
                                'steps_corrected_violations': int(sample_trace[:, 1, 2].sum()),
                                'steps_clipped_violations': int(sample_trace[:, 2, 2].sum())})
                        if start == 0 and seed == run['seeds'][0]:
                            torch.save({'ids': sample_ids, 'clean': clean.cpu(), 'observed': image.cpu(),
                                        'output': result.cpu(), 'trace': telemetry},
                                       destination / f'examples_{noise_level}_{input_name}_{name}.pt')
                        atomic_json(destination / 'heartbeat.json', dict(batch_start=start, noise_level=noise_level,
                            seed=seed, input=input_name, group=name, rows=len(rows), updated=time.time()))
        write_csv(output_csv, rows)
        atomic_json(destination / 'summary.json', summarize(rows))
        print(f'{start+len(subset)}/{len(indices)} images: {len(rows)} rows', flush=True)
    run.update(status='completed', finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               rows=len(rows), csv_sha256=file_hash(output_csv),
               elapsed_seconds=sum(row['seconds'] for row in rows))
    atomic_json(destination / 'run.json', run)


if __name__ == '__main__':
    main()
