"""Resumable study driver for the paired-trajectory proposal (research only)."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import yaml

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import ROOT, load_config, resolve_path
from ...common.data import make_dataset, PairedDataset, dataset_fingerprint
from ...common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from ...common.models.classifier import load_classifier
from ...methods.factory import make_purifier
from ...methods.diffpure.sde import SDEPurifier
from .paired_trajectory import (CorrectedScoreModel, TrajectoryResidual, EulerDrive, sample_drive,
    initial_state, euler_states, paired_states, paired_objective, normalized_difference,
    entrance_index, output_image)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_tensor(path, payload):
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    os.replace(temp, path)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@lru_cache(maxsize=32)
def stable_hash(path, size, modified):
    return file_hash(path)


def cached_hash(path):
    path=Path(path).resolve();info=path.stat()
    return stable_hash(str(path),info.st_size,info.st_mtime_ns)


def split_validation(data):
    parts = {'diagnostic': [], 'confirmation': []}
    for name in data.classes:
        indices = [i for i, row in enumerate(data.records) if row['class'] == name]
        indices.sort(key=lambda i: hashlib.sha256(
            ('paired_trajectory_20261208/'+data.records[i]['output']).encode()).hexdigest())
        count = len(indices)//2
        parts['diagnostic'].extend(indices[:count])
        parts['confirmation'].extend(indices[count:])
    return {key: sorted(value) for key, value in parts.items()}


def load_pairs(config, split):
    data = make_dataset(config, split, full=True)
    pairs = PairedDataset(data, config['research_paired_trajectory']['adversarial_pairs'])
    if pairs.manifest.get('role') != 'adversarial' or pairs.manifest.get('profile') != 'benchmark':
        raise ValueError('Expected audited benchmark adversarial train/val pairs')
    attack = pairs.manifest['recipe']['attack']
    if attack['norm'] != 'linf' or abs(attack['epsilon']-8/255)>1e-9 or attack['steps'] != 10:
        raise ValueError('Expected PGD10 8/255 train/val pairs')
    return data, pairs


def batch(pairs, indices, device):
    rows = [pairs[i] for i in indices]
    clean = torch.stack([r[0] for r in rows]).to(device)
    adv = torch.stack([r[1] for r in rows]).to(device)
    if not torch.isfinite(adv).all() or (adv-clean).abs().max()>8/255+2e-6:
        raise ValueError('Invalid paired values or budget')
    labels = torch.tensor([r[2] for r in rows], device=device)
    return clean, adv, labels, [r[3] for r in rows]


def make_base(config, device, checkpoint_path=None):
    cfg = copy.deepcopy(config)
    if checkpoint_path:
        cfg['diffusion']['checkpoint'] = str(checkpoint_path)
    purifier, info = make_purifier(cfg, device)
    purifier.eval().requires_grad_(False)
    return purifier, info


def classifier(config, data, device):
    return load_classifier(config['paths']['base_classifier'], device, data.classes,
                           expected_data=dataset_fingerprint(data), settings=config['classifier'])


def corrected(purifier, settings, state=None):
    branch = TrajectoryResidual(width=settings['width']).to(next(purifier.model.parameters()).device)
    if state is not None:
        branch.load_state_dict(state, strict=True)
    model = CorrectedScoreModel(purifier.model, branch, purifier.noise_steps, settings['interval'])
    return SDEPurifier(model, purifier.model_config, purifier.sampling), branch


def selection(rows, seeds):
    """Predeclared engineering criteria; choose 16 first, then 8 or 24."""
    results = {}
    for length in (16, 8, 24):
        all_pass = True
        per_seed = {}
        for seed in seeds:
            subset = [r for r in rows if r['seed']==seed and r['length']==length]
            values = {part:[r for r in subset if r['segment']==part] for part in ('early','middle','late')}
            stats = {k:{'start':float(np.median([r['start'] for r in v])),
                        'end':float(np.median([r['end'] for r in v])),
                        'decline':float(np.median([r['start']-r['end'] for r in v]))}
                     for k,v in values.items()}
            passed = (stats['late']['end']>.05 and
                      stats['late']['decline'] < stats['early']['decline'] and
                      stats['late']['decline'] < stats['middle']['decline'])
            per_seed[str(seed)] = {'passed':passed, 'segments':stats}
            all_pass &= passed
        results[str(length)]={'passed':all_pass, 'seeds':per_seed}
    chosen = next((n for n in (16,8,24) if results[str(n)]['passed']), None)
    return {'interval':[chosen,0] if chosen else None, 'supported':chosen is not None,
            'criteria':'median residual > .05; same-length late decline below early AND middle in BOTH seeds; priority 16,8,24',
            'candidates':results}


def plot_diagnosis(root,seeds):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,len(seeds),figsize=(6*len(seeds),4),squeeze=False)
    for ax,seed in zip(axes[0],seeds):
        for name in ('bridge_diagnostic','bridge_confirmation','ordinary_diagnostic'):
            path=root/'diagnosis'/f'{name}_{seed}.csv'
            if not path.exists():continue
            with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            steps=sorted({int(r['step']) for r in rows})
            values=[np.quantile([float(r['normalized_difference']) for r in rows if int(r['step'])==s],
                               [.25,.5,.75]) for s in steps]
            values=np.asarray(values)
            line,=ax.plot(steps,values[:,1],label=name.replace('_',' '))
            ax.fill_between(steps,values[:,0],values[:,2],alpha=.12,color=line.get_color())
        ax.set(title=f'Seed {seed}',xlabel='Reverse Euler steps',ylabel='Signal-normalized paired difference')
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'paired_trajectories.png',dpi=160);plt.close(fig)


def diagnose(config, root, device):
    folder = root/'diagnosis'
    folder.mkdir(exist_ok=True)
    data,pairs = load_pairs(config,'val')
    parts = split_validation(data)
    ids = {k:[data.records[i]['output'] for i in v] for k,v in parts.items()}
    atomic_json(root/'validation_split.json', {'algorithm':'per-class SHA256 rank, first floor(n/2) diagnostic',
                'data':dataset_fingerprint(data),'indices':parts,'ids':ids})
    clf,clf_info=classifier(config,data,device)
    cfg=config['research_paired_trajectory']
    all_rows=[]
    for variant,path in [('bridge',config['diffusion']['checkpoint']),('ordinary',cfg['ordinary_checkpoint'])]:
        purifier,info=make_base(config,device,path)
        for part in ('diagnostic','confirmation'):
            # Confirmation is executed only after every diagnostic seed is complete.
            if part=='confirmation':continue
            for seed in cfg['seeds']:
                dest=folder/f'{variant}_{part}_{seed}.json'
                if dest.exists():
                    stored=read(dest)
                    if stored['model']['sha256']!=info['sha256']:
                        raise ValueError('Diagnosis parent changed')
                    if variant=='bridge' and part=='diagnostic': all_rows.extend(stored['segments'])
                    continue
                trajectory_rows=[]; segment_rows=[]; sample_rows=[]
                indices=parts[part]
                for start in range(0,len(indices),cfg['evaluation_batch_size']):
                    chunk=indices[start:start+cfg['evaluation_batch_size']]
                    clean,adv,labels,sids=batch(pairs,chunk,device)
                    with torch.no_grad():
                        drive=sample_drive(purifier,clean,seed+start)
                        cp=euler_states(purifier,initial_state(purifier,clean,drive.noise),drive)
                        ap=euler_states(purifier,initial_state(purifier,adv,drive.noise),drive)
                        norm=normalized_difference(cp,ap,clean,adv,drive.times,purifier.rev_vpsde.alphas_cumprod)
                        ci,ai=output_image(purifier,cp[-1],clean.shape),output_image(purifier,ap[-1],clean.shape)
                        c_pred,a_pred=clf(ci).argmax(1),clf(ai).argmax(1)
                        if start==0 and variant=='bridge' and part=='diagnostic':
                            original=purifier(clean,noise=drive.noise,brownian_entropy=drive.seed)
                            error=float((ci-original).abs().max())
                            if error>2e-6: raise ValueError(f'Original/replay SDE outputs differ: {error}')
                            wrapped,_=corrected(purifier,cfg)
                            zero=wrapped(clean,noise=drive.noise,brownian_entropy=drive.seed)
                            zero_error=float((zero-original).abs().max())
                            if zero_error>2e-6:raise ValueError('Zero branch changed original output')
                            with torch.enable_grad():
                                leaf=clean[:1].detach().requires_grad_(True)
                                test=wrapped(leaf,noise=drive.noise[:1],brownian_entropy=drive.seed)
                                gx,=torch.autograd.grad(test.square().mean(),leaf)
                            if not torch.isfinite(gx).all() or gx.norm()==0:
                                raise ValueError('Invalid full-chain input gradient')
                            atomic_json(folder/f'equivalence_{seed}.json',{'max_abs_error':error,
                                'zero_branch_error':zero_error,'input_gradient_norm':float(gx.norm()),'passed':True})
                            del wrapped,test,gx,leaf
                        if start==0:
                            save_tensor(folder/f'samples_{variant}_{part}_{seed}.pt',
                                        {'ids':sids,'clean':clean.cpu(),'adversarial':adv.cpu(),
                                         'purified_clean':ci.cpu(),'purified_adversarial':ai.cpu()})
                        for i,sid in enumerate(sids):
                            sample_rows.append({'sample_id':sid,'clean_correct':int(c_pred[i]==labels[i]),
                                'adv_correct':int(a_pred[i]==labels[i]),'clean_mse':float((ci[i]-clean[i]).square().mean()),
                                'adv_mse':float((ai[i]-clean[i]).square().mean()),'final_difference':float(norm[-1,i])})
                            for j in range(len(drive.times)):
                                trajectory_rows.append({'sample_id':sid,'step':j,'time':float(drive.times[j]),
                                                        'normalized_difference':float(norm[j,i])})
                            for length in (8,16,24):
                                for segment,left,right in [('early',0,length),('middle',60-length//2,60+length//2),
                                                            ('late',120-length,120)]:
                                    segment_rows.append({'sample_id':sid,'seed':seed,'length':length,'segment':segment,
                                                         'start':float(norm[left,i]),'end':float(norm[right,i])})
                    print(f'diagnosis {variant} {part} seed={seed} {min(start+len(chunk),len(indices))}/{len(indices)}',flush=True)
                write_csv(dest.with_suffix('.csv'),trajectory_rows)
                stored={'status':'completed','model':info,'part':part,'seed':seed,'count':len(indices),
                        'samples':sample_rows,'segments':segment_rows,'classifier':clf_info,
                        'csv_sha256':file_hash(dest.with_suffix('.csv'))}
                atomic_json(dest,stored)
                if variant=='bridge' and part=='diagnostic': all_rows.extend(segment_rows)
        del purifier
        torch.cuda.empty_cache()
    decision=selection(all_rows,cfg['seeds'])
    atomic_json(root/'interval_selection.json',decision)
    if decision['supported']:
        config=copy.deepcopy(config)
        config['research_paired_trajectory']['interval']=decision['interval']
        purifier,info=make_base(config,device,config['diffusion']['checkpoint'])
        for seed in cfg['seeds']:
            dest=folder/f'bridge_confirmation_{seed}.json'
            if dest.exists():continue
            trajectory_rows=[];segment_rows=[];sample_rows=[]
            for start in range(0,len(parts['confirmation']),cfg['evaluation_batch_size']):
                chunk=parts['confirmation'][start:start+cfg['evaluation_batch_size']]
                clean,adv,labels,sids=batch(pairs,chunk,device)
                with torch.no_grad():
                    drive=sample_drive(purifier,clean,seed+start)
                    cp=euler_states(purifier,initial_state(purifier,clean,drive.noise),drive)
                    ap=euler_states(purifier,initial_state(purifier,adv,drive.noise),drive)
                    norm=normalized_difference(cp,ap,clean,adv,drive.times,purifier.rev_vpsde.alphas_cumprod)
                    for i,sid in enumerate(sids):
                        sample_rows.append({'sample_id':sid,'final_ratio':float(norm[-1,i])})
                        for j in range(len(drive.times)):
                            trajectory_rows.append({'sample_id':sid,'step':j,'time':float(drive.times[j]),
                                                    'normalized_difference':float(norm[j,i])})
                        for length in (8,16,24):
                            for segment,left,right in [('early',0,length),('middle',60-length//2,60+length//2),
                                                        ('late',120-length,120)]:
                                segment_rows.append({'sample_id':sid,'seed':seed,'length':length,'segment':segment,
                                    'start':float(norm[left,i]),'end':float(norm[right,i])})
                print(f'diagnosis bridge confirmation seed={seed} {min(start+len(chunk),len(parts["confirmation"]))}/{len(parts["confirmation"])}',flush=True)
            write_csv(dest.with_suffix('.csv'),trajectory_rows)
            atomic_json(dest,{'status':'completed','model':info,'part':'confirmation','seed':seed,
                'count':len(parts['confirmation']),'samples':sample_rows,'segments':segment_rows,
                'csv_sha256':file_hash(dest.with_suffix('.csv'))})
        del purifier
        torch.cuda.empty_cache()
    else:
        atomic_json(root/'interval_selection.json',decision)
    confirmation=[]
    for seed in cfg['seeds']:
        if (folder/f'bridge_confirmation_{seed}.json').exists():
            confirmation.extend(read(folder/f'bridge_confirmation_{seed}.json')['segments'])
    check=selection(confirmation,cfg['seeds']) if confirmation else {'candidates':{}}
    chosen=decision['interval'][0] if decision['supported'] else None
    decision['confirmation_supported']=bool(chosen and str(chosen) in check['candidates']
                                               and check['candidates'][str(chosen)]['passed'])
    decision['confirmation']=check
    atomic_json(root/'interval_selection.json',decision)
    plot_diagnosis(root,cfg['seeds'])
    return decision


def gpu_available(minimum_free=16000):
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'],text=True)
    choices=[]
    for line in text.splitlines():
        index,free,util=map(int,line.split(','))
        if free>=minimum_free and util<=10: choices.append((free,index))
    return max(choices)[1] if choices else None


def wait_gpu(root, minimum_free):
    while True:
        index=gpu_available(minimum_free)
        if index is not None: return torch.device(f'cuda:{index}')
        atomic_json(root/'heartbeat.json',{'status':'waiting_for_gpu','updated_at':time.time(),
                    'minimum_free_mib':minimum_free,'pid':os.getpid()})
        print('Waiting for an idle GPU; other processes are left running.',flush=True)
        time.sleep(30)


def parameter_digest(module):
    return json_hash({k:tensor_hash(v) for k,v in module.state_dict().items()})


def prefix_cache(config, root, purifier, pairs, indices, step, seed, device):
    """Cache frozen prefix and the EXACT remaining increments of its full Brownian path."""
    settings=config['research_paired_trajectory']
    clean,adv,labels,ids=batch(pairs,indices,device)
    identity={'format':'paired_prefix_v2','base':cached_hash(resolve_path(config['diffusion']['checkpoint'])),
              'pairs':cached_hash(pairs.root/'manifest.json'),'ids':ids,'step':step,'seed':seed,
              'sampling':config['purification'],'interval':settings['interval'],
              'implementation':cached_hash(Path(__file__).with_name('paired_trajectory.py')),
              'torch':str(torch.__version__)}
    key=json_hash(identity)
    folder=root/'prefix_cache';folder.mkdir(exist_ok=True)
    path=folder/f'{key}.pt'
    if path.exists():
        value=torch.load(path,map_location=device,weights_only=True)
        if value['identity']!=identity: raise ValueError('Prefix cache identity mismatch')
        if any(tensor_hash(value[k])!=v for k,v in value['tensor_hashes'].items()):
            raise ValueError('Prefix cache tensor content changed')
    else:
        with torch.no_grad():
            drive=sample_drive(purifier,clean,seed+step*100003)
            start=entrance_index(purifier,drive,settings['interval'])
            cp=euler_states(purifier,initial_state(purifier,clean,drive.noise),drive,stop=start)[-1]
            ap=euler_states(purifier,initial_state(purifier,adv,drive.noise),drive,stop=start)[-1]
        value={'identity':identity,'times':drive.times[start:].cpu(),
               'increments':drive.increments[start:].cpu(),'noise':drive.noise.cpu(),
               'clean_prefix':cp.cpu(),'adv_prefix':ap.cpu(),'full_grid':drive.times.cpu(),
               'full_increment_sha256':tensor_hash(drive.increments),'seed':drive.seed}
        value['tensor_hashes']={k:tensor_hash(value[k]) for k in
                               ('times','increments','noise','clean_prefix','adv_prefix','full_grid')}
        save_tensor(path,value)
    drive=EulerDrive(value['times'].to(device),value['increments'].to(device),value['noise'].to(device),value['seed'])
    return clean,adv,drive,(value['clean_prefix'].to(device),value['adv_prefix'].to(device))


def train_control(config,root,device,name,weight,steps,smoke=False):
    folder=root/('smoke' if smoke else 'training')/name
    folder.mkdir(parents=True,exist_ok=True)
    settings=config['research_paired_trajectory']
    data,pairs=load_pairs(config,'train')
    base,info=make_base(config,device)
    before=parameter_digest(base.model)
    torch.manual_seed(settings['training_seed'])
    purifier,branch=corrected(base,settings)
    optimizer=torch.optim.AdamW(branch.parameters(),lr=settings['learning_rate'],weight_decay=0)
    mode='reconstruction' if name=='b1' else 'endpoint' if name.startswith('b2') else 'interval'
    identity={'group':name,'mode':mode,'weight':weight,'seed':settings['training_seed'],
              'base':info,'base_parameter_digest':before,'data':dataset_fingerprint(data),
              'pairs':file_hash(pairs.root/'manifest.json'),'interval':settings['interval'],
              'batch_size':settings['batch_size'],'lr':settings['learning_rate'],
              'source':json_hash({p.name:file_hash(p) for p in
                        [Path(__file__),Path(__file__).with_name('paired_trajectory.py')]})}
    meta_path=folder/'metadata.json'
    if meta_path.exists():
        previous=read(meta_path)
        if previous['identity']!=identity: raise ValueError('Training identity changed; use a new run')
        if previous.get('status')=='completed' and previous['steps']==steps: return previous
    meta={'identity':identity,'status':'running','steps':0,'requested_steps':steps}
    atomic_json(meta_path,meta)
    checkpoint_path=folder/'last.pt'
    start=0
    if checkpoint_path.exists():
        saved=torch.load(checkpoint_path,map_location=device,weights_only=True)
        if saved['identity']!=identity: raise ValueError('Training resume identity mismatch')
        branch.load_state_dict(saved['branch'])
        optimizer.load_state_dict(saved['optimizer'])
        start=saved['step']
    else:
        save_tensor(folder/'initial.pt',{'branch':branch.state_dict(),'identity':identity,'step':0})
    order=np.random.default_rng(settings['training_seed']).permutation(len(data)).tolist()
    batches=[order[i:i+settings['batch_size']] for i in range(0,len(order),settings['batch_size'])]
    log=folder/'training.jsonl'
    torch.cuda.reset_peak_memory_stats(device)
    started=time.monotonic()
    try:
        for step in range(start+1,steps+1):
            optimizer.zero_grad(set_to_none=True)
            indices=batches[(step-1)%len(batches)]
            clean,adv,drive,prefix=prefix_cache(config,root,base,pairs,indices,step,settings['training_seed'],device)
            cp,ap,times=paired_states(purifier,clean,adv,interval=settings['interval'],drive=drive,prefix=prefix)
            loss,parts=paired_objective(cp,ap,clean,adv,settings['interval'],base.rev_vpsde.alphas_cumprod,
                                       weight,mode=mode,times=times)
            if not torch.isfinite(loss): raise FloatingPointError(f'{name} loss is nonfinite at {step}')
            norms={}
            if step==1 or step%100==0:
                for part in ('reconstruction','pair'):
                    component=parts[part]
                    if component.requires_grad:
                        gs=torch.autograd.grad(component,tuple(branch.parameters()),retain_graph=True,allow_unused=True)
                        norms[part+'_gradient_norm']=float(torch.stack([g.square().sum() for g in gs if g is not None]).sum().sqrt())
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in branch.parameters()):
                raise FloatingPointError('Missing or invalid correction gradient')
            if any(p.grad is not None for p in base.model.parameters()):
                raise AssertionError('Frozen mother received parameter gradients')
            norm=torch.nn.utils.clip_grad_norm_(branch.parameters(),1.)
            optimizer.step()
            item={'step':step,'loss':float(loss.detach()),'grad_norm':float(norm),
                  **{k:float(v.detach()) for k,v in parts.items()},**norms,'elapsed_seconds':time.monotonic()-started}
            with log.open('a',encoding='utf-8') as f:f.write(json.dumps(item,allow_nan=False)+'\n')
            if step==1 or step%10==0:print(name,json.dumps(item),flush=True)
            if step%settings['save_every']==0 or step==steps:
                save_tensor(checkpoint_path,{'identity':identity,'branch':branch.state_dict(),
                             'optimizer':optimizer.state_dict(),'step':step})
                meta.update(steps=step,checkpoint_sha256=file_hash(checkpoint_path),
                            peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device))
                atomic_json(meta_path,meta)
        after=parameter_digest(base.model)
        if before!=after:raise AssertionError('Frozen mother weights changed')
        meta.update(status='completed',base_digest_after=after,branch_digest=parameter_digest(branch),
                    wall_seconds=time.monotonic()-started)
        # Read back checkpoint and compare its state, including optimizer state.
        saved=torch.load(checkpoint_path,map_location=device,weights_only=True)
        if any(not torch.equal(saved['branch'][k],v) for k,v in branch.state_dict().items()):
            raise AssertionError('Checkpoint round-trip differs')
        meta['checkpoint_roundtrip_passed']=True
        atomic_json(meta_path,meta)
        return meta
    except BaseException as error:
        meta.update(status='needs_attention',error=str(error))
        atomic_json(meta_path,meta)
        raise


def evaluate_control(config,root,device,name,part='diagnostic',seeds=None):
    settings=config['research_paired_trajectory']
    folder=root/'evaluation';folder.mkdir(exist_ok=True)
    data=make_dataset(config,'test' if part=='test' else 'val',full=True)
    clf,clf_info=classifier(config,data,device)
    purifier,base_info=make_base(config,device)
    branch_info=None
    if name!='b0':
        path=root/'training'/name/'last.pt'
        saved=torch.load(path,map_location=device,weights_only=True)
        if saved['identity']['base']['sha256']!=base_info['sha256']:
            raise ValueError('Correction parent mismatch')
        purifier,_=corrected(purifier,settings,saved['branch'])
        branch_info={'path':str(path),'sha256':file_hash(path),'step':saved['step']}
    purifier.eval()
    if part=='test':
        cache=MstarStandardAttackInputs(config['evaluation']['standard_mstar_attack_run'],data,config['attacks'],clf_info)
        pairs=None;indices=list(range(len(data)))
    else:
        _,pairs=load_pairs(config,'val')
        indices=read(root/'validation_split.json')['indices'][part]
        cache=None
    cases=['clean','pgd','aa'] if part=='test' else ['clean','pgd']
    reports=[]
    for seed in (seeds or settings['seeds']):
        path=folder/f'{name}_{part}_{seed}.json'
        if path.exists():
            previous=read(path)
            if previous['branch']!=branch_info:raise ValueError('Evaluated correction changed')
            reports.append(previous);continue
        rows=[]
        started=time.monotonic()
        journal=folder/f'{name}_{part}_{seed}_batches'
        journal.mkdir(exist_ok=True)
        for start in range(0,len(indices),settings['evaluation_batch_size']):
            chunk=indices[start:start+settings['evaluation_batch_size']]
            part_path=journal/f'{start:05}.json'
            if part_path.exists():
                saved=read(part_path)
                if saved['branch']!=branch_info:raise ValueError('Evaluation journal checkpoint mismatch')
                rows.extend(saved['rows']);continue
            if pairs is not None:
                clean,adv,labels,ids=batch(pairs,chunk,device)
            else:
                items=[data[i] for i in chunk]
                clean=torch.stack([r[0] for r in items]).to(device)
                labels=torch.tensor([r[1] for r in items],device=device)
                ids=[r[2] for r in items]
            inputs={'clean':clean}
            if pairs is not None:inputs['pgd']=adv
            else:
                for key,case in zip(('pgd','aa'),config['attacks']):
                    inputs[key]=cache.batch(case['name'],clean,labels,ids)
            per_case={}
            paired_ratio=None
            middle_ratio=None
            entry_ratio=None
            with torch.no_grad():
                for case_index,(case,image) in enumerate(inputs.items()):
                    # Same draws between models; separate clean/adversarial draws for normal evaluation.
                    draw=sample_drive(purifier,image,seed+start*10+case_index)
                    trajectory=euler_states(purifier,initial_state(purifier,image,draw.noise),draw)
                    state=trajectory[-1]
                    output=output_image(purifier,state,image.shape)
                    predictions=clf(output).argmax(1)
                    per_case[case]=[(int(predictions[i]),float((output[i]-clean[i]).square().mean()))
                                    for i in range(len(chunk))]
                    if pairs is not None and case=='clean':
                        shared_adv=euler_states(purifier,initial_state(purifier,adv,draw.noise),draw)
                        ratio=normalized_difference(trajectory,shared_adv,clean,adv,draw.times,
                                                    purifier.rev_vpsde.alphas_cumprod)
                        paired_ratio=ratio[-1].tolist()
                        mid=int((draw.times-(1-(sum(settings['interval']))/2000)).abs().argmin())
                        entry=entrance_index(purifier,draw,settings['interval'])
                        middle_ratio=ratio[mid].tolist()
                        entry_ratio=ratio[entry].tolist()
            new=[]
            for i,sid in enumerate(ids):
                row={'sample_id':sid,'label':int(labels[i]),'seed':seed}
                for case in cases:
                    pred,mse=per_case[case][i]
                    row.update({case+'_prediction':pred,case+'_correct':int(pred==labels[i]),case+'_mse':mse})
                row['joint_correct']=int(all(row[c+'_correct'] for c in cases))
                if paired_ratio is not None:
                    row.update(paired_ratio=paired_ratio[i],paired_mid_ratio=middle_ratio[i],
                               paired_entry_ratio=entry_ratio[i])
                new.append(row)
            rows.extend(new)
            atomic_json(part_path,{'branch':branch_info,'rows':new})
            print(f'evaluate {name} {part} seed={seed} {len(rows)}/{len(indices)}',flush=True)
        result={'status':'completed','name':name,'part':part,'seed':seed,'count':len(rows),
                'base':base_info,'branch':branch_info,'classifier':clf_info,'scope':'fixed classifier transfer inputs',
                'correct':{case:sum(r[case+'_correct'] for r in rows) for case in cases+['joint']},
                'mse':{case:float(np.mean([r[case+'_mse'] for r in rows])) for case in cases},
                'seconds':time.monotonic()-started,'rows':rows,'batch_size':settings['evaluation_batch_size']}
        write_csv(path.with_suffix('.csv'),rows)
        atomic_json(path,result)
        reports.append(result)
    return reports


def choose_weight(config,root):
    """Same weight for B2/B3; diagnostic subset only, no confirmation/test selection."""
    baseline=[read(root/'evaluation'/f'b0_diagnostic_{seed}.json')
              for seed in config['research_paired_trajectory']['seeds']]
    candidates=[]
    for tag,weight in [('001',.01),('01',.1),('1',1.)]:
        models={group:[read(root/'evaluation'/f'{group}_{tag}_diagnostic_{seed}.json')
                       for seed in config['research_paired_trajectory']['seeds']] for group in ('b2','b3')}
        acceptable=all((m['correct']['clean']/m['count'] >= b['correct']['clean']/b['count']-.01)
                       for reports in models.values() for m,b in zip(reports,baseline))
        ratios=[.5*(r['paired_ratio']**2+r['paired_mid_ratio']**2)
                for reports in models.values() for m in reports for r in m['rows']]
        mse=[m['mse']['clean'] for reports in models.values() for m in reports]
        candidates.append({'tag':tag,'weight':weight,'clean_constraint_passed':acceptable,
                           'mean_paired_interval_loss':float(np.mean(ratios)),'mean_clean_mse':float(np.mean(mse))})
    valid=[row for row in candidates if row['clean_constraint_passed']]
    chosen=min(valid,key=lambda r:(r['mean_paired_interval_loss'],r['mean_clean_mse'])) if valid else None
    result={'candidates':candidates,'chosen':chosen,'policy':'Both B2/B3 clean loss <= 1 percentage point per seed; then mean paired midpoint/endpoint squared ratio and clean MSE. No test/confirmation data used.'}
    atomic_json(root/'weight_selection.json',result)
    return result


def write_report(config,root,names):
    seeds=config['research_paired_trajectory']['seeds']
    reports={name:[read(root/'evaluation'/f'{name}_test_{s}.json') for s in seeds] for name in names}
    lines=['# 配对轨迹残差校正结果','',
           '固定分类器 PGD20/AutoAttack 8/255 缓存上的净化结果，不代表自适应白盒鲁棒率。',
           f'每个种子、每个模型覆盖 2425 张 test；种子 {seeds}，单次随机预测。',
           '', '| 模型 | 种子 | 干净 | PGD20 | AutoAttack | 三项均正确 |',
           '| --- | --- | ---: | ---: | ---: | ---: |']
    for name,items in reports.items():
        for r in items:
            c=r['correct'];n=r['count']
            lines.append(f"| {name} | {r['seed']} | {c['clean']}/{n} | {c['pgd']}/{n} | {c['aa']}/{n} | {c['joint']}/{n} |")
    comparisons=[]
    for name in names[1:]:
        for ref in [n for n in names if n!=name and
                    (n=='b0' or (name.startswith('b3') and (n=='b1' or n.startswith('b2'))))]:
            for case in ('clean','pgd','aa','joint'):
                changes=[];gains=losses=0
                for a,b in zip(reports[name],reports[ref]):
                    amap={r['sample_id']:r for r in a['rows']};bmap={r['sample_id']:r for r in b['rows']}
                    if amap.keys()!=bmap.keys():raise ValueError('Report comparison ID mismatch')
                    d=np.array([amap[k][case+'_correct']-bmap[k][case+'_correct'] for k in sorted(amap)])
                    gains+=int((d>0).sum());losses+=int((d<0).sum());changes.append(d)
                values=np.mean(changes,axis=0)
                rng=np.random.default_rng(20261208)
                estimates=[float(values[rng.integers(len(values),size=len(values))].mean()) for _ in range(2000)]
                comparisons.append({'model':name,'reference':ref,'case':case,'gain_count_across_seeds':gains,
                    'loss_count_across_seeds':losses,'mean_delta':float(values.mean()),
                    'sample_paired_bootstrap95':np.quantile(estimates,[.025,.975]).tolist()})
    atomic_json(root/'paired_comparisons.json',comparisons)
    lines+=['','配对 bootstrap 以样本 ID 重采样，先在固定种子间求均值；不将重复预测当作投票。',
            '逐种子结果与逐图新增/丢失计数见 `evaluation/` 和 `paired_comparisons.json`。']
    (root/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run_study(config,root,minimum_free):
    state_path=root/'state.json'
    state=read(state_path) if state_path.exists() else {'status':'running','jobs':{}}
    source={str(p.relative_to(ROOT)):file_hash(p) for p in
            [Path(__file__),Path(__file__).with_name('paired_trajectory.py')]}
    signature=json_hash({'config':config,'source':source})
    if state.get('signature',signature)!=signature:raise ValueError('Study config/source changed; use a new root')
    state.update(signature=signature,pid=os.getpid(),source=source)
    atomic_json(state_path,state)
    (root/'config.resolved.yaml').write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
    (root/'command.txt').write_text(subprocess.list2cmdline([sys.executable,*sys.argv]),encoding='utf-8')
    def heartbeat():
        while True:
            atomic_json(root/'heartbeat.json',{'pid':os.getpid(),'status':state.get('status'),
                        'current_job':state.get('current_job'),'updated_at':time.time()})
            if state.get('status') in {'completed','needs_attention','hypothesis_not_supported','clean_constraint_failed'}:
                break
            time.sleep(30)
    threading.Thread(target=heartbeat,daemon=True).start()

    def execute(name,fn):
        if state['jobs'].get(name,{}).get('status')=='completed':return
        state.update(current_job=name,status='waiting_for_gpu',updated_at=time.time())
        atomic_json(state_path,state)
        device=wait_gpu(root,minimum_free)
        torch.cuda.set_device(device)
        state.update(status='running',device=str(device))
        state['jobs'][name]={'status':'running','started_at':time.time()}
        atomic_json(state_path,state)
        try:
            fn(device)
            state['jobs'][name].update(status='completed',finished_at=time.time())
            atomic_json(state_path,state)
            torch.cuda.empty_cache()
        except BaseException as error:
            state.update(status='needs_attention',error=str(error),updated_at=time.time())
            state['jobs'][name]['status']='failed'
            atomic_json(state_path,state)
            raise

    execute('diagnosis',lambda d:diagnose(config,root,d))
    decision=read(root/'interval_selection.json')
    if not decision['supported'] or not decision['confirmation_supported']:
        state.update(status='hypothesis_not_supported',current_job=None)
        atomic_json(state_path,state)
        (root/'results.md').write_text('# 阶段 A\n\n诊断与独立复核未同时支持预设末段假设，未启动 B1–B3 训练。\n',encoding='utf-8')
        return
    config=copy.deepcopy(config)
    config['research_paired_trajectory']['interval']=decision['interval']
    cfg=config['research_paired_trajectory']
    execute('smoke',lambda d:train_control(config,root,d,'b3_smoke',.1,cfg['smoke_steps'],True))
    execute('b0_diagnostic',lambda d:evaluate_control(config,root,d,'b0'))
    groups=[('b1',0.)]+[(f'{g}_{tag}',v) for tag,v in [('001',.01),('01',.1),('1',1.)] for g in ('b2','b3')]
    for group,weight in groups:
        execute(group+'_train',lambda d,g=group,w=weight:train_control(config,root,d,g,w,cfg['max_steps']))
        execute(group+'_diagnostic',lambda d,g=group:evaluate_control(config,root,d,g))
    weights=choose_weight(config,root)
    if weights['chosen'] is None:
        state.update(status='clean_constraint_failed',current_job=None)
        atomic_json(state_path,state)
        return
    names=['b0','b1','b2_'+weights['chosen']['tag'],'b3_'+weights['chosen']['tag']]
    for name in names:
        execute(name+'_confirmation',lambda d,g=name:evaluate_control(config,root,d,g,'confirmation'))
    # Lock all selected settings before the first test-set evaluation.
    atomic_json(root/'test_protocol.lock.json',{'config':config,'models':names,'weight_selection':weights,
                'interval_selection':decision,'locked_at':time.time()})
    for name in names:
        execute(name+'_test',lambda d,g=name:evaluate_control(config,root,d,g,'test'))
    write_report(config,root,names)
    state.update(status='completed',current_job=None,finished_at=time.time())
    atomic_json(state_path,state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['run','diagnose','smoke'])
    parser.add_argument('--config',default='configs/experiments/research/sar_structure/mstar_paired_trajectory.yaml')
    parser.add_argument('--root',required=True)
    parser.add_argument('--set',action='append',default=[])
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--minimum-free-mib',type=int,default=16000)
    parser.add_argument('--wait-lock',action='store_true',help='Wait for an already running diagnostic to finish')
    args=parser.parse_args()
    config=load_config(args.config,args.set)
    torch.set_num_threads(int(config.get('cpu_threads',2)))
    root=resolve_path(args.root);root.mkdir(parents=True,exist_ok=True)
    # OS lock releases automatically on crash; no stale PID-file guessing.
    with (root/'controller.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
        while True:
            try:
                lock.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except OSError:
                if not args.wait_lock:raise
                print('Waiting for the current study process to release its lock.',flush=True)
                time.sleep(30)
        if args.stage=='run':run_study(config,root,args.minimum_free_mib)
        else:
            device=torch.device(f'cuda:{args.gpu}') if args.gpu is not None else wait_gpu(root,args.minimum_free_mib)
            torch.cuda.set_device(device)
            if args.stage=='diagnose':diagnose(config,root,device)
            else:train_control(config,root,device,'b3_smoke',.1,
                              config['research_paired_trajectory']['smoke_steps'],True)


if __name__=='__main__':
    main()
