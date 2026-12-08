"""Matched direct/bridge training with explicit clean auxiliary slots."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from ...common.artifacts import atomic_json,file_hash,json_hash
from ...common.data import make_dataset,PairedDataset,dataset_fingerprint
from ...common.config import resolve_path
from ...common.models.diffusion import load_diffusion
from ...common.training.state import cpu_state
from ...methods.diffpure.asc_supervision import paired_noise
from .bridge import bridge_noise


GROUPS={'d0':('direct',False),'d1':('direct',True),
        'b0':('adbm_bridge',False),'b1':('adbm_bridge',True)}


def matched_noise(process,clean,observed,gaussian,times,path,endpoint=119):
    if path=='direct':return paired_noise(process,clean,observed,gaussian,times)
    if path=='adbm_bridge':return bridge_noise(process,clean,observed,gaussian,times,endpoint)
    raise ValueError('Unknown training path')


def slot_loss(model,process,clean,observed,times,gaussian,path):
    """Inputs in [0,1]; retain upstream epsilon and learned-variance training loss."""
    clean=clean*2-1;observed=observed*2-1
    noise=matched_noise(process,clean,observed,gaussian,times,path)
    return process.training_losses(model,clean,times,noise=noise)['loss'].mean()


def matched_objective(model,process,clean,observed,times,noise,group):
    if group not in GROUPS or len(clean)!=2:raise ValueError('Exactly two matched slots required')
    path,zero=GROUPS[group]
    main=slot_loss(model,process,clean[:1],observed[:1],times[:1],noise[:1],path)
    aux=slot_loss(model,process,clean[1:],clean[1:] if zero else observed[1:],times[1:],noise[1:],path)
    return .75*main+.25*aux,{'main':main,'auxiliary':aux}


def draw_batch(data,step,seed,device):
    """Per-step RNG makes all groups and resumes share IDs, t and Gaussian noise."""
    rng=np.random.default_rng(seed+step*100003)
    indices=rng.choice(len(data),2,replace=False).tolist()
    rows=[data[i] for i in indices]
    clean=torch.stack([r[0] for r in rows]).to(device)
    observed=torch.stack([r[1] for r in rows]).to(device)
    times=torch.tensor(rng.integers(0,120,size=2),device=device,dtype=torch.long)
    gaussian=torch.randn(clean.shape,device=device,generator=torch.Generator(device=device).manual_seed(seed+step*7919))
    return clean,observed,times,gaussian,[r[3] for r in rows]


@torch.no_grad()
def reconstruction_validation(model,process,pairs,indices,device):
    """Same four times and clean/observed recovery target for all four groups."""
    total=count=0
    model.eval()
    for index in indices:
        clean,observed,_,_=pairs[index]
        clean=clean[None].to(device)*2-1
        for value in (clean,observed[None].to(device)*2-1):
            for t in (9,39,79,119):
                times=torch.tensor([t],device=device)
                noise=torch.randn(clean.shape,device=device,
                      generator=torch.Generator(device=device).manual_seed(20261208+index*131+t))
                state=process.q_sample(value,times,noise=noise)
                output=model(state,times)[:,:1]
                restored=process._predict_xstart_from_eps(state,times,output)
                total+=float(((restored-clean)/2).square().mean());count+=1
    model.train()
    return total/count


def train(config,root,device,group,steps,smoke=False):
    cfg=copy.deepcopy(config);settings=cfg['clean_preservation']
    cfg['diffusion']['checkpoint']=settings['native_checkpoint']
    model,process,info=load_diffusion(cfg,device,trainable=True)
    train_data=make_dataset(cfg,'train',full=True)
    pairs=PairedDataset(train_data,cfg['research_paired_trajectory']['adversarial_pairs'])
    val=make_dataset(cfg,'val',full=True)
    val_pairs=PairedDataset(val,cfg['research_paired_trajectory']['adversarial_pairs'])
    from .clean_preservation import split_validation
    val_indices=split_validation(val)['diagnostic']
    if smoke:val_indices=val_indices[:2]
    folder=root/('smoke' if smoke else 'training')/group;folder.mkdir(parents=True,exist_ok=True)
    source={str(p):file_hash(p) for p in [Path(__file__),Path(__file__).with_name('clean_preservation.py')]}
    identity={'group':group,'initialization':info,'settings':settings,'sampling':cfg['purification'],
              'train':dataset_fingerprint(train_data),'val':dataset_fingerprint(val),
              'pairs_sha256':file_hash(pairs.root/'manifest.json'),'source':source,'slots':[.75,.25]}
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings['learning_rate'],weight_decay=0)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    start=0;best=float('inf');last=folder/'last.pt'
    if last.exists():
        payload=torch.load(last,map_location=device,weights_only=True)
        if payload['identity']!=identity:raise ValueError('Training identity changed')
        start=payload['step'];best=payload['best_validation_loss']
        model.load_state_dict(payload['state_dict']);optimizer.load_state_dict(payload['optimizer'])
        ema={k:v.to(device) for k,v in payload['ema_state_dict'].items()}
    meta={'status':'running','identity':identity,'steps':start,'steps_requested':steps}
    atomic_json(folder/'metadata.json',meta)
    model.train();began=time.monotonic()
    try:
        for step in range(start+1,steps+1):
            clean,observed,t,noise,ids=draw_batch(pairs,step,settings['training_seed'],device)
            if not torch.isfinite(observed).all() or (clean-observed).abs().max()>8/255+2e-6:
                raise ValueError('Training pair budget mismatch')
            optimizer.zero_grad(set_to_none=True)
            loss,parts=matched_objective(model,process,clean,observed,t,noise,group)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite matched loss')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(grad):raise FloatingPointError('Nonfinite gradient')
            optimizer.step()
            with torch.no_grad():
                for key,value in model.state_dict().items():
                    if value.is_floating_point():ema[key].lerp_(value,1-settings['ema_decay'])
                    else:ema[key].copy_(value)
            if step==1 or step%10==0:
                item={'step':step,'loss':float(loss),'main':float(parts['main']),
                      'auxiliary':float(parts['auxiliary']),'grad_norm':float(grad),
                      'ids':ids,'timesteps':t.tolist(),'gaussian_sha256':__import__('hashlib').sha256(noise.detach().cpu().numpy().tobytes()).hexdigest(),
                      'elapsed_seconds':time.monotonic()-began}
                with (folder/'training.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(item)+'\n')
                print(group,json.dumps(item),flush=True)
            if step%settings['save_every']==0 or step==steps:
                raw=cpu_state(model)
                model.load_state_dict(ema)
                validation=reconstruction_validation(model,process,val_pairs,val_indices,device)
                model.load_state_dict(raw)
                improved=validation<best;best=min(best,validation)
                payload={'format':'advpur_diffusion_v1','method':'diffpure','profile':'smoke' if smoke else 'benchmark',
                    'model_config':cfg['diffusion']['model'],'state_dict':raw,
                    'ema_state_dict':{k:v.detach().cpu() for k,v in ema.items()},
                    'optimizer':optimizer.state_dict(),'step':step,'identity':identity,
                    'training_config':cfg,'data_fingerprint':dataset_fingerprint(train_data),
                    'validation_fingerprint':dataset_fingerprint(val),'best_validation_loss':best}
                tmp=last.with_suffix('.tmp');torch.save(payload,tmp);os.replace(tmp,last)
                if improved:
                    tmp=folder/'best.tmp';torch.save(payload,tmp);os.replace(tmp,folder/'best.pt')
                meta.update(steps=step,validation_mse=validation,best_validation_mse=best,
                            checkpoint_sha256=file_hash(last))
                atomic_json(folder/'metadata.json',meta)
        meta.update(status='completed',elapsed_seconds=time.monotonic()-began,
                    effective_samples=steps*2,unet_calls=steps*2)
        atomic_json(folder/'metadata.json',meta)
        return meta
    except BaseException as error:
        meta.update(status='needs_attention',error=str(error));atomic_json(folder/'metadata.json',meta)
        raise
