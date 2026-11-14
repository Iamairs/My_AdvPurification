"""Evidence checks for full experiments, independent of a queue's status labels."""
from pathlib import Path
import csv
import json
import math

import torch
import yaml

from ...common.artifacts import file_hash
from ...common.config import resolve_path
from ...common.data import make_dataset, dataset_fingerprint


def audit_evaluation(directory, config, *, batch_size, expected_cases, checkpoint_sha256=None, test_count=2425):
    directory=resolve_path(directory)
    meta=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
    actual=yaml.safe_load((directory/'config.resolved.yaml').read_text(encoding='utf-8'))
    summary=json.loads((directory/'metrics/summary.json').read_text(encoding='utf-8'))
    data=make_dataset(config,'test',full=True)
    expected_data=dataset_fingerprint(data)
    policy=config['evaluation'].get('arithmetic','default')
    if actual['evaluation'].get('arithmetic','default')!=policy:
        raise ValueError('Evaluation numerical execution condition changed')
    if policy=='strict_fp32':
        execution=meta['artifacts'].get('arithmetic',{})
        expected={'policy':'strict_fp32','cudnn_allow_tf32':False,'matmul_allow_tf32':False,
                  'cudnn_deterministic':True,'cudnn_benchmark':False,'deterministic_algorithms':True,
                  'deterministic_warn_only':False,'float32_matmul_precision':'highest','cublas_workspace':':4096:8'}
        if execution!=expected:
            raise ValueError('Strict FP32 deterministic arithmetic evidence missing')
    if (meta['status']!='completed' or meta['profile']!='benchmark' or actual['profile']!='benchmark' or
        meta['method']!=config['method'] or actual['evaluation']['batch_size']!=batch_size or
        actual['evaluation'].get('split','test')!='test' or actual.get('attacks',[])!=expected_cases):
        raise ValueError('Evaluation completion/profile/method/batch/protocol mismatch')
    if meta['artifacts']['data']!=expected_data or len(data)!=test_count or summary['count']!=test_count:
        raise ValueError('Evaluation does not cover the fixed full test dataset')
    if checkpoint_sha256 and meta['artifacts']['models']['classifier']['sha256']!=checkpoint_sha256:
        raise ValueError('Evaluation used a different trained checkpoint')
    if config['method']=='sgcif_vae':
        if meta['artifacts']['models'].get('experiment_mode')!='full_system':
            raise ValueError('SGCIF full-system experiment cannot be replaced by a module adaptation')
        if actual['sgcif_vae']['model']!=config['sgcif_vae']['model'] or actual['sgcif_vae']['objective_settings']!=config['sgcif_vae']['objective_settings']:
            raise ValueError('SGCIF model/objective identity differs')
    with (directory/'metrics/per_sample.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    ids=[record['output'] for record in data.records]
    if [row['sample_id'] for row in rows]!=ids:
        raise ValueError('Per-sample rows omit, duplicate or reorder test samples')
    classes=len(data.classes)
    for row,record in zip(rows,data.records):
        y=data.class_to_idx[record['class']]
        prediction=int(row['clean_prediction'])
        if int(row['label'])!=y or not 0<=prediction<classes or int(row['clean_correct'])!=int(prediction==y):
            raise ValueError('Invalid per-sample clean labels/predictions')
        union=int(row['clean_correct'])
        for case in expected_cases:
            name=case['name']; p=int(row[name+'_prediction']); correct=int(row[name+'_correct'])
            delta=float(row[name+'_linf']); l2=float(row[name+'_l2'])
            if (not 0<=p<classes or correct!=int(p==y) or not math.isfinite(delta) or not math.isfinite(l2) or
                delta<0 or delta>float(case['epsilon'])+2e-6):
                raise ValueError('Invalid per-sample attack decision/budget')
            union &= correct
        if int(row['all_attacks_correct'])!=union:
            raise ValueError('Empirical union omitted clean or attack errors')
    if config['method']=='sgcif_vae':
        for index,row in enumerate(rows):
            if (int(row['cohort_batch'])!=index//batch_size or int(row['cohort_index'])!=index%batch_size or
                    int(row['cohort_size'])!=min(batch_size,len(rows)-(index//batch_size)*batch_size)):
                raise ValueError('Per-sample cohort identity/size changed')
    if summary['clean_correct']!=sum(int(r['clean_correct']) for r in rows):
        raise ValueError('Summary clean count differs from per-sample evidence')
    if abs(summary['empirical_union_accuracy']-sum(int(r['all_attacks_correct']) for r in rows)/len(rows))>1e-12:
        raise ValueError('Summary empirical union differs from per-sample evidence')
    tensors=[]
    for case in expected_cases:
        name=case['name']
        if case['norm']!='linf': raise ValueError('This suite audit fixes the Linf threat')
        if case.get('algorithm')=='autoattack':
            implementation=meta['artifacts'].get('attack_implementation_'+name,{})
            if case.get('attacks_to_run')==['square']:
                if implementation.get('algorithm')!='official_autoattack_square_only' or implementation.get('square_queries')!=5000:
                    raise ValueError('Official full-query Square evidence missing')
            elif (implementation.get('algorithm')!='official_autoattack' or implementation.get('attacks')!=['apgd-ce','apgd-dlr'] or
                    (implementation.get('iterations'),implementation.get('eot'),implementation.get('restarts'))!=(100,20,1)):
                raise ValueError('Official full-budget randomized AA evidence missing')
        if summary['attacks'][name]['correct']!=sum(int(r[name+'_correct']) for r in rows):
            raise ValueError('Attack summary differs from per-sample evidence')
        files=sorted((directory/'adversarial'/name).glob('*.pt'))
        found=[]
        for i,path in enumerate(files):
            if path.name!=f'{i:07d}.pt': raise ValueError('Adversarial shard gap')
            saved=torch.load(path,map_location='cpu',weights_only=True)
            shard_ids=saved['sample_ids']; start=len(found)
            expected_ids=ids[start:start+len(shard_ids)]
            if shard_ids!=expected_ids or saved['threat']!=case or saved['data_fingerprint']!=expected_data:
                raise ValueError('Saved attack tensor identity/protocol/data differs')
            originals=[data[j] for j in range(start,start+len(shard_ids))]
            clean=torch.stack([r[0] for r in originals])
            labels=torch.tensor([r[1] for r in originals])
            adv=saved['images']
            if (adv.shape!=clean.shape or not torch.equal(saved['labels'],labels) or not torch.isfinite(adv).all() or
                adv.min()<0 or adv.max()>1 or (adv-clean).abs().max()>float(case['epsilon'])+2e-6):
                raise ValueError('Saved attack tensor has invalid shape/labels/pixels/budget')
            if config['method']=='sgcif_vae' and not torch.equal(saved['clean_cohort'],clean):
                raise ValueError('Saved clean companions differ from the actual cohort')
            linf=(adv-clean).flatten(1).abs().amax(1)
            l2=(adv-clean).flatten(1).norm(dim=1)
            for j,value in enumerate(linf):
                if abs(float(value)-float(rows[start+j][name+'_linf']))>2e-6:
                    raise ValueError('Saved perturbation differs from reported budget')
                if abs(float(l2[j])-float(rows[start+j][name+'_l2']))>1e-4:
                    raise ValueError('Saved perturbation differs from reported L2 diagnostic')
            found.extend(shard_ids)
            tensors.append({'path':str(path.relative_to(directory)),'sha256':file_hash(path)})
        if found!=ids:
            raise ValueError('Adversarial tensors do not cover the entire test split')
    return {'passed':True,'run':str(directory),'count':len(rows),'batch_size':batch_size,
            'checkpoint_sha256':meta['artifacts']['models']['classifier']['sha256'],
            'summary':summary,'tensor_artifacts':tensors,
            'metadata_sha256':file_hash(directory/'metadata.json'),'per_sample_sha256':file_hash(directory/'metrics/per_sample.csv')}


def audit_training(directory, config):
    from .checkpoint import FORMAT
    from .source import provenance
    directory=resolve_path(directory)
    meta=json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
    if meta['status']!='completed' or meta['method']!='sgcif_vae' or meta['profile']!='benchmark':
        raise ValueError('Training run is not a completed formal SGCIF-VAE run')
    fingerprints={s:dataset_fingerprint(make_dataset(config,s,full=True)) for s in ('train','val')}
    if meta['artifacts']['data_train']!=fingerprints['train'] or meta['artifacts']['data_val']!=fingerprints['val']:
        raise ValueError('Training did not use the fixed complete train/val splits')
    best_sha=None; best_epoch=None
    for name in ('best','last'):
        path=directory/'checkpoints'/f'{name}.pt'
        p=torch.load(path,map_location='cpu',weights_only=True)
        if (p.get('format')!=FORMAT or p.get('profile')!='benchmark' or not p.get('training_complete') or
                p['model_settings']!=config['sgcif_vae']['model'] or p['objective_settings']!=config['sgcif_vae']['objective_settings'] or
                p['source']!=provenance() or p['data_fingerprint']!=fingerprints['train'] or
                p['validation_fingerprint']!=fingerprints['val']):
            raise ValueError('Checkpoint provenance/model/objective/data/completion mismatch')
        for key in ('attack','lr','betas','lr_step','lr_gamma','batch_size','epochs','validation_batch_size','validation_attack'):
            if p['training_config']['sgcif_training'][key]!=config['sgcif_training'][key]:
                raise ValueError('Checkpoint training/selection protocol changed: '+key)
        if any(t.is_floating_point() and not torch.isfinite(t).all() for t in p['state_dict'].values()):
            raise ValueError('Non-finite trained parameters/buffers')
        if name=='last' and p['epoch']!=100:
            raise ValueError('Last checkpoint is not the configured 100th epoch')
        if name=='best':
            if p.get('training_finished_epoch')!=100 or not 1<=p['epoch']<=100:
                raise ValueError('Best checkpoint lacks full training/selection provenance')
            best_sha,best_epoch=file_hash(path),p['epoch']
        del p
    return {'passed':True,'run':str(directory),'checkpoint':str(directory/'checkpoints/best.pt'),
            'checkpoint_sha256':best_sha,'best_epoch':best_epoch,'training_epochs':100,
            'metadata_sha256':file_hash(directory/'metadata.json')}
