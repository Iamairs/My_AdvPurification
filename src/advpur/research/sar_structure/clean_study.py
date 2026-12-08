"""Run and journal the evidence-gated clean-preservation study on one chosen GPU."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import torch
import yaml

from ...common.artifacts import atomic_json,file_hash
from ...common.config import load_config,resolve_path
from .clean_preservation import run as diagnose
from .clean_training import train


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def wait_memory(device_index,minimum=6000):
    import subprocess
    while True:
        output=subprocess.check_output(['nvidia-smi',f'--id={device_index}',
                '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
        if int(output.strip())>=minimum:return
        print(f'GPU {device_index}: waiting for {minimum} MiB free; no other process is changed.',flush=True)
        time.sleep(30)


def evidence(root):
    values={}
    for part in ('diagnostic','confirmation'):
        summary=read(root/part/'summary.json')['models']
        lookup={(r['model'],r['seed']):r for r in summary}
        values[part]=[]
        for seed in (20261114,20261208):
            direct,bridge=lookup['direct_pairs',seed],lookup['bridge',seed]
            values[part].append({'seed':seed,'direct_flips':direct['clean_flipped_wrong'],
                'bridge_flips':bridge['clean_flipped_wrong'],
                'same_denominator':direct['original_correct']==bridge['original_correct'],
                'supports_extra_direct_damage':direct['clean_flipped_wrong']>bridge['clean_flipped_wrong']})
    supported=all(r['same_denominator'] and r['supports_extra_direct_damage'] for v in values.values() for r in v)
    result={'subsets':values,'supports_training':supported,
            'criterion':'Direct pairing flips more originally correct clean inputs than bridge in both seeds and both validation subsets.',
            'scope':'Conservative preregistered engineering gate; does not prove causal attribution.'}
    atomic_json(root/'stage_a_decision.json',result)
    return supported


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/experiments/research/sar_structure/mstar_clean_preservation.yaml')
    p.add_argument('--root',required=True);p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--classifier',required=True);p.add_argument('--minimum-free-mib',type=int,default=6000)
    p.add_argument('--adopt-diagnostic',help='Wait for and verify an already running A1 diagnostic directory')
    args=p.parse_args()
    root=resolve_path(args.root);root.mkdir(parents=True,exist_ok=True)
    config=load_config(args.config,['paths.base_classifier='+args.classifier])
    state_path=root/'state.json'
    state=read(state_path) if state_path.exists() else {'jobs':{}}
    source={str(path):file_hash(path) for path in [Path(__file__),Path(__file__).with_name('clean_preservation.py'),
                                                 Path(__file__).with_name('clean_training.py')]}
    if state.get('source',source)!=source:raise ValueError('Source changed; use a new study root')
    state.update(status='running',source=source,pid=os.getpid(),gpu=args.gpu)
    atomic_json(state_path,state)
    stop=threading.Event()
    def heartbeat():
        while not stop.is_set():
            atomic_json(root/'heartbeat.json',{'pid':os.getpid(),'status':state['status'],
                'job':state.get('current_job'),'updated_at':time.time()})
            stop.wait(30)
    threading.Thread(target=heartbeat,daemon=True).start()
    device=torch.device(f'cuda:{args.gpu}')
    def job(name,fn):
        if state['jobs'].get(name,{}).get('status')=='completed':return
        state.update(current_job=name,status='waiting_for_memory');atomic_json(state_path,state)
        wait_memory(args.gpu,args.minimum_free_mib)
        state.update(status='running');state['jobs'][name]={'status':'running','started_at':time.time()}
        atomic_json(state_path,state)
        fn()
        state['jobs'][name].update(status='completed',finished_at=time.time());atomic_json(state_path,state)
        torch.cuda.empty_cache()
    try:
        if args.adopt_diagnostic and state['jobs'].get('diagnostic',{}).get('status')!='completed':
            source_dir=resolve_path(args.adopt_diagnostic)
            state.update(status='waiting_for_diagnostic',current_job='diagnostic');atomic_json(state_path,state)
            deadline=time.monotonic()+7200
            while not (source_dir/'summary.json').exists():
                if time.monotonic()>deadline:raise TimeoutError('Existing diagnostic has not completed in 2 hours')
                print('Waiting for the existing A1 diagnostic; no duplicate GPU job launched.',flush=True)
                time.sleep(30)
            summary=read(source_dir/'summary.json')
            if summary['status']!='completed' or summary['part']!='diagnostic':
                raise ValueError('Adopted A1 diagnostic is not complete')
            for name in ('ordinary','bridge','direct_pairs'):
                for seed in (20261114,20261208):
                    manifest=source_dir/name/f'diagnostic_{seed}.json'
                    proof=read(manifest)
                    if proof['status']!='completed' or file_hash(manifest.with_suffix('.csv'))!=proof['csv_sha256']:
                        raise ValueError('Adopted A1 data failed CSV hash verification')
            shutil.copytree(source_dir,root/'diagnostic',dirs_exist_ok=True)
            adopted={str(p.relative_to(source_dir)):file_hash(p) for p in source_dir.rglob('*') if p.is_file()}
            for name,digest in adopted.items():
                if file_hash(root/'diagnostic'/name)!=digest:raise ValueError('Diagnostic copy changed content')
            atomic_json(root/'adopted_diagnostic.json',{'source':str(source_dir),'files':adopted})
            state['jobs']['diagnostic']={'status':'completed','adopted_from':str(source_dir)}
            atomic_json(state_path,state)
        for part in ('a0','diagnostic','confirmation'):
            job(part,lambda part=part:diagnose(SimpleNamespace(config=args.config,output=str(root/part),
                gpu=args.gpu,part=part,seeds=[20261114] if part=='a0' else [20261114,20261208],
                batch_size=10 if part=='a0' else 32,classifier=args.classifier)))
        if evidence(root):
            for group in ('d0','d1','b0','b1'):
                job(group+'_smoke',lambda group=group:train(config,root,device,group,20,smoke=True))
            for group in ('d0','d1','b0','b1'):
                job(group+'_screen_train',lambda group=group:train(config,root,device,group,2000))
            models={group:str(root/'training'/group/'last.pt') for group in ('d0','d1','b0','b1')}
            job('screen_diagnostic',lambda:diagnose(SimpleNamespace(config=args.config,output=str(root/'screen_diagnostic'),
                gpu=args.gpu,part='diagnostic',seeds=[20261114,20261208],batch_size=32,
                models=models,classifier=args.classifier)))
            state['status']='screening_complete_review_required'
        else:state['status']='stage_a_complete_training_gate_not_met'
        state['current_job']=None
    except BaseException as error:
        state.update(status='needs_attention',error=str(error));raise
    finally:
        atomic_json(state_path,state);stop.set()
        atomic_json(root/'heartbeat.json',{'pid':os.getpid(),'status':state['status'],
                    'job':state.get('current_job'),'updated_at':time.time()})


if __name__=='__main__':main()
