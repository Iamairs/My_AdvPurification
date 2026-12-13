"""Paired validation metrics and sample-clustered comparisons for staged restoration."""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ...common.artifacts import atomic_json, file_hash
from ...common.config import resolve_path
from ...common.data import dataset_fingerprint
from ...common.models.classifier import load_classifier
from ...common.models.diffusion import DiffusionPurifier, load_diffusion
from .staged_restoration import (ConditionalUNet, MeanCorrectionHead, StagedRestorer,
    conditions, decompose, masks)
from .staged_training import load_pairs, source_identity


def noises_for_ids(ids, seed, device):
    """Coefficient-attached random numbers shared by group order and batch partition."""
    values = []
    for sid in ids:
        entropy = int.from_bytes(hashlib.sha256(f'{seed}/{sid}'.encode()).digest()[:8], 'little') % (2**63-1)
        generator = torch.Generator(device=device).manual_seed(entropy)
        values.append(torch.randn(1, 3, 64, 64, generator=generator, device=device))
    return torch.cat(values)


def stage_noises(cond, assignment, field):
    first, second = masks(cond, assignment)
    # Every coefficient uses the same independent Gaussian field, whichever phase owns it.
    return {'first': field*first, 'second': field*second}


def detail_metrics(image, clean, cond):
    mean, detail = decompose(image)
    true_mean, true_detail = decompose(clean)
    error = (detail-true_detail).square()
    known = cond['known'].bool()
    result = {'mean_mse': (mean-true_mean).square().flatten(1).mean(1),
              'image_mse': (image-clean).square().flatten(1).mean(1)}
    for name, mask in [('uncertain', ~known), ('certain', known)]:
        count = mask.flatten(1).sum(1)
        result[name+'_count'] = count
        result[name+'_detail_mse'] = (error*mask).flatten(1).sum(1)/count.clamp_min(1)
    positive, negative = cond['lower'] > 0, cond['upper'] < 0
    flip = (positive & (detail <= 0)) | (negative & (detail >= 0))
    violated = (positive & (detail < cond['lower']-1e-6)) | (negative & (detail > cond['upper']+1e-6))
    result['flip_count'] = flip.flatten(1).sum(1)
    result['violation_count'] = violated.flatten(1).sum(1)
    result['interval_outside_count'] = ((detail < cond['lower']-1e-6) |
                                       (detail > cond['upper']+1e-6)).flatten(1).sum(1)
    return result


def write_csv(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    temp.replace(path)


def summary(rows):
    output = []
    groups = sorted({r['group'] for r in rows})
    for seed in sorted({r['seed'] for r in rows}):
        for case in ('clean', 'pgd10'):
            for group in groups:
                subset = [r for r in rows if r['seed'] == seed and r['input'] == case and
                          r['group'] == group and r['state'] == 'final']
                if not subset:
                    continue
                item = dict(seed=seed, input=case, group=group, count=len(subset),
                            correct=sum(r['correct'] for r in subset))
                for key in ('image_mse', 'mean_mse', 'uncertain_detail_mse', 'certain_detail_mse',
                            'paired_output_mse', 'seconds_per_image', 'magnitude_mask_iou'):
                    item[key] = sum(r[key] for r in subset)/len(subset)
                certain_count = sum(r['certain_count'] for r in subset)
                all_count = certain_count + sum(r['uncertain_count'] for r in subset)
                item['certain_coefficient_count'] = certain_count
                item['all_coefficient_count'] = all_count
                item['flip_rate'] = sum(r['flip_count'] for r in subset)/max(1, certain_count)
                item['interval_outside_rate'] = sum(r['interval_outside_count'] for r in subset)/max(1, all_count)
                for baseline in ('unpurified', 'single'):
                    reference = {r['sample_id']: r for r in rows if r['seed'] == seed and
                        r['input'] == case and r['group'] == baseline and r['state'] == 'final'}
                    if reference:
                        item[baseline+'_rescued'] = sum(r['correct'] and not reference[r['sample_id']]['correct'] for r in subset)
                        item[baseline+'_ruined'] = sum(not r['correct'] and reference[r['sample_id']]['correct'] for r in subset)
                output.append(item)
    return output


def clustered_comparison(rows, candidate='uncertain_then_certain', repetitions=2000):
    """Bootstrap samples by original image, retaining both draws of each image together."""
    findings = {}
    rng = np.random.default_rng(20261114)
    for case in ('clean', 'pgd10'):
        reference = {(r['sample_id'], r['seed']): r for r in rows if r['input'] == case and
                     r['group'] == 'single' and r['state'] == 'final'}
        selected = [r for r in rows if r['input'] == case and r['group'] == candidate and r['state'] == 'final']
        if not selected or not reference:
            continue
        ids = sorted({r['sample_id'] for r in selected})
        values = []
        for sid in ids:
            draw = [r for r in selected if r['sample_id'] == sid]
            values.append([np.mean([r[k]-reference[(sid,r['seed'])][k] for r in draw])
                for k in ('correct','uncertain_detail_mse','certain_detail_mse')])
        matrix = np.asarray(values)
        boot = matrix[rng.integers(len(matrix), size=(repetitions,len(matrix)))].mean(1)
        findings[case] = dict(count=len(ids), metrics=['accuracy_delta','uncertain_mse_delta','certain_mse_delta'],
            mean=matrix.mean(0).tolist(), interval_95=np.quantile(boot,[.025,.975],axis=0).T.tolist())
    return findings


@torch.no_grad()
def evaluate_study(config, study_root, output_dir, device, *, smoke=False, limit=None):
    root, destination = resolve_path(study_root), resolve_path(output_dir)
    if destination.exists():
        raise FileExistsError('Evaluation destination exists')
    identity = json.loads((root/'identity.json').read_text(encoding='utf-8'))
    if identity['source'] != source_identity():
        raise ValueError('Training source differs from evaluation source; audit before reuse')
    is_smoke = identity['profile'] == 'smoke'
    if is_smoke and not smoke:
        raise ValueError('Smoke checkpoints cannot enter benchmark evaluation')
    if limit is not None and (not smoke or limit < 1):
        raise ValueError('Partial evaluation requires smoke mode and a positive limit')
    cfg = identity['settings']; epsilon = cfg['epsilon']
    data, pairs = load_pairs(config,'val')
    fingerprint = dataset_fingerprint(data)
    partition = json.loads(resolve_path(cfg['evaluation']['validation_split']).read_text(encoding='utf-8'))
    if fingerprint['sample_ids_sha256'] != partition['data']['sample_ids_sha256']:
        raise ValueError('Validation split sample identity differs')
    part = config['staged_restoration']['evaluation']['split']
    if part not in ('diagnostic','confirmation'):
        raise ValueError('Test is excluded from this screening entry point')
    ids = partition['ids'][part]
    if limit is not None:
        ids = ids[:limit]
    positions = {r['output']: i for i,r in enumerate(data.records)}
    classifier, clf_info = load_classifier(config['paths']['base_classifier'],device,data.classes,
        expected_data=fingerprint,settings=config['classifier'])
    expected_classifier = config['classifier'].get('sha256')
    if not expected_classifier or clf_info['sha256'] != expected_classifier:
        raise ValueError('Evaluation classifier must be explicitly pinned by SHA-256')
    locked_classifier = '5a563920cb294a632334848f804affdbdd29161c846bcfd5385be295856a12f3'
    head_payload = torch.load(root/'mean_head.pt',map_location='cpu',weights_only=True)
    head = MeanCorrectionHead(head_payload['hidden']).to(device)
    head.load_state_dict(head_payload['state_dict']); head.eval().requires_grad_(False)
    systems = []; checkpoint_info = {}
    for variant in cfg['training']['variants']:
        path = root/variant/'last.pt'
        payload = torch.load(path,map_location='cpu',weights_only=True)
        if payload['mean_sha256'] != file_hash(root/'mean_head.pt') or payload['identity'] != head_payload['identity']:
            raise ValueError('Group mean-head or training identity differs')
        model = ConditionalUNet(tuple(cfg['model']['channels']), cfg['model']['blocks_per_level']).to(device)
        model.load_state_dict(payload['ema_state_dict']);model.eval().requires_grad_(False)
        systems.append((variant,StagedRestorer(head,model,epsilon,cfg['training']['sampling_steps'],
            cfg['training']['diffusion_steps'],variant,disconnected=variant=='disconnected',
            eta=cfg['evaluation']['eta'],regression=variant=='regression',
            clip_residual=bool(cfg['training'].get('clip_residual', True)))))
        checkpoint_info[variant] = {'sha256':file_hash(path),'step':payload['step']}
    native_info = None
    # Historical 128x128 DDIM has the same call budget but a different network.
    # Smoke runs exercise only the new small-network pipeline.
    if cfg['evaluation'].get('native_ddim_baseline', True) and not smoke:
        if file_hash(resolve_path(config['diffusion']['checkpoint'])) != config['research_observation_constraints']['checkpoint_sha256']:
            raise ValueError('Historical DDIM prior SHA-256 differs')
        model, process, native_info = load_diffusion(config, device)
        native = DiffusionPurifier(model, process, config['diffusion']['model'], config['purification'])
        if native.nfe != 30 or native.noise_steps != 120 or native.sampler != 'ddim':
            raise ValueError('Historical baseline requires the December 13 DDIM120/30 configuration')
        systems.append(('native_ddim', native.eval()))
    destination.mkdir(parents=True)
    rows = []; bs = int(cfg['evaluation']['batch_size']); seeds = cfg['evaluation']['seeds']
    report = {'status':'running','profile':'smoke' if smoke or is_smoke else 'benchmark','partition':part,
        'count':len(ids),'seeds':seeds,'samples':ids,'classifier':clf_info,'dataset':fingerprint,
        'checkpoints':checkpoint_info,'mean_head_sha256':file_hash(root/'mean_head.pt'),
        'native_ddim':native_info,'classifier_matches_locked_protocol':clf_info['sha256']==locked_classifier,
        'classifier_matches_attack_cache':pairs.manifest['recipe']['attack_classifier']['sha256']==clf_info['sha256'],
        'source':source_identity(),'training_provenance':json.loads((root/'provenance.json').read_text(encoding='utf-8')),
        'validation_split_sha256':file_hash(resolve_path(cfg['evaluation']['validation_split'])),
        'scope':'validation-only fixed classifier-transfer PGD10; this evaluation does not measure adaptive robustness'}
    atomic_json(destination/'evaluation.json',report)
    for start in range(0,len(ids),bs):
        batch_ids = ids[start:start+bs]; batch = [pairs[positions[sid]] for sid in batch_ids]
        clean = torch.stack([r[0] for r in batch]).to(device)
        adversarial = torch.stack([r[1] for r in batch]).to(device)
        labels = torch.tensor([r[2] for r in batch],device=device)
        if (clean-adversarial).abs().max() > epsilon+2e-6:
            raise ValueError('Evaluation pair exceeds budget')
        for seed in seeds:
            field = noises_for_ids(batch_ids,seed,device); clean_outputs = {}
            for case,image in [('clean',clean),('pgd10',adversarial)]:
                mu,d = decompose(image); cond = conditions(image,epsilon,mu+head(mu,d,epsilon))
                _,magnitude = masks(cond,'magnitude');known = cond['known']
                intersection = (magnitude*known).flatten(1).sum(1)
                union = ((magnitude+known)>0).flatten(1).sum(1)
                overlap = intersection/union.clamp_min(1)
                for group,system in [('unpurified',None),*systems]:
                    started = time.monotonic(); calls = []
                    if system is None:
                        states = {'final':image}; mean_calls = 0
                    elif group == 'native_ddim':
                        hook = system.model.register_forward_hook(lambda *_: calls.append(1))
                        outputs = []
                        if device.type=='cuda':torch.cuda.synchronize(device)
                        started = time.monotonic()
                        try:
                            for i, sid in enumerate(batch_ids):
                                draw = int.from_bytes(hashlib.sha256(f'{seed}/{sid}/native'.encode()).digest()[:8], 'little') % (2**63-1)
                                with torch.random.fork_rng(devices=[device] if device.type=='cuda' else []):
                                    torch.random.default_generator.manual_seed(draw)
                                    if device.type=='cuda':torch.cuda.manual_seed(draw)
                                    outputs.append(system(image[i:i+1]))
                        finally:
                            hook.remove()
                        states = {'final':torch.cat(outputs)}; mean_calls = 0
                        if len(calls) != 30*len(image):
                            raise AssertionError('Historical DDIM call budget differs')
                    else:
                        hook = system.denoiser.register_forward_hook(lambda *_: calls.append(1))
                        try:
                            restored = system(image,stage_noises(cond,group,field),return_states=True)
                        finally:
                            hook.remove()
                        states = {'first':restored['first'],'preclip':restored['raw'],'final':restored['output']}
                        mean_calls = 1
                        expected = 2 if group=='regression' else 2*cfg['training']['sampling_steps']
                        if len(calls)!=expected:
                            raise AssertionError('Actual U-Net call count differs from declared budget')
                    if device.type=='cuda':torch.cuda.synchronize(device)
                    duration = (time.monotonic()-started)/len(image)
                    output = states['final']
                    if case=='clean':clean_outputs[group] = output
                    paired = (output-clean_outputs[group]).square().flatten(1).mean(1)
                    for state_name,value in states.items():
                        if not torch.isfinite(value).all():raise FloatingPointError('Non-finite sampled restoration')
                        measured = detail_metrics(value,clean,cond)
                        prediction = classifier(value.clamp(0,1)).argmax(1)
                        metrics_cpu = {k:v.cpu().tolist() for k,v in measured.items()}
                        for i,sid in enumerate(batch_ids):
                            rows.append(dict(sample_id=sid,seed=seed,input=case,group=group,state=state_name,
                                label=int(labels[i]),prediction=int(prediction[i]),correct=int(prediction[i]==labels[i]),
                                paired_output_mse=float(paired[i]),seconds_per_image=duration,
                                model_calls=len(calls)/len(image) if group=='native_ddim' else len(calls),
                                mean_head_calls=mean_calls,magnitude_mask_iou=float(overlap[i]),
                                **{k:v[i] for k,v in metrics_cpu.items()}))
                    if start==0 and seed==seeds[0]:
                        torch.save({'ids':batch_ids,'clean':clean.cpu(),'observed':image.cpu(),
                            'states':{k:v.cpu() for k,v in states.items()}},destination/f'examples_{case}_{group}.pt')
        write_csv(destination/'per_image.csv',rows)
        atomic_json(destination/'summary.json',summary(rows))
        atomic_json(destination/'heartbeat.json',{'completed':start+len(batch_ids),'count':len(ids)})
    report.update(status='completed',rows=len(rows),csv_sha256=file_hash(destination/'per_image.csv'))
    atomic_json(destination/'evaluation.json',report)
    atomic_json(destination/'paired_comparison.json',clustered_comparison(rows))
    return report
