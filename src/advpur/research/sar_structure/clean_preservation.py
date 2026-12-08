"""Diagnostics for identifying when VP-SDE purification alters clean inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import sys
import math

import numpy as np
import torch

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.config import load_config, resolve_path
from ...common.data import make_dataset, PairedDataset, dataset_fingerprint
from ...common.models.classifier import load_classifier
from ...common.models.diffusion import load_diffusion
from ...methods.diffpure.sde import SDEPurifier
from .paired_study import batch as paired_batch
from .paired_trajectory import sample_drive, initial_state, euler_states, output_image


CHECKPOINTS={
    'ordinary':'outputs/diffpure/mstar_soc/resnet18/train_diffusion/2026-12-04/benchmark__s20261114__142522_6746c716/checkpoints/best.pt',
    'bridge':'outputs/diffpure/research_bridge_frequency_20261207/training/bridge/diffpure/mstar_soc/resnet18/train_diffusion/2026-12-07/benchmark__s20261114__134910_44b5fb55/checkpoints/best.pt',
    'direct_pairs':'outputs/diffpure/research_bridge_frequency_20261207/training/direct_pairs/diffpure/mstar_soc/resnet18/train_diffusion/2026-12-07/benchmark__s20261114__134910_0b31d119/checkpoints/best.pt',
}
STAGES=[0,8,16,24,40,56,72,88,100,108,112,116,120]


def split_validation(data, salt='clean_preservation_20261208'):
    result={'diagnostic':[],'confirmation':[]}
    for label in data.classes:
        indices=[i for i,r in enumerate(data.records) if r['class']==label]
        indices.sort(key=lambda i:hashlib.sha256(f'{salt}/{data.records[i]["output"]}'.encode()).hexdigest())
        n=2*len(indices)//3
        result['diagnostic'].extend(indices[:n]);result['confirmation'].extend(indices[n:])
    return {k:sorted(v) for k,v in result.items()}


def stable_flip(correct, stages=STAGES):
    """First two consecutive recorded errors, restricted to wrong final prediction."""
    if len(correct)!=len(stages):raise ValueError('Stage/decision lengths differ')
    first=next((stages[i] for i in range(len(correct)-1) if not correct[i] and not correct[i+1]),None)
    return {'stable_flip_stage':first if not correct[-1] else None,
            'final_only_flip':bool(all(correct[:-1]) and not correct[-1]),
            'recovered':bool(any(not v for v in correct[:-1]) and correct[-1])}


def load_system(config,checkpoint,device):
    cfg=json.loads(json.dumps(config))
    cfg['diffusion']['checkpoint']=str(checkpoint)
    model,process,info=load_diffusion(cfg,device)
    purifier=SDEPurifier(model,cfg['diffusion']['model'],cfg['purification'])
    purifier.eval().requires_grad_(False)
    return cfg,purifier,process,info


def x0_estimate(purifier,state,solver_time):
    forward_time=(1-solver_time).expand(len(state)).to(state)
    network_time=purifier.rev_vpsde._scale_timesteps(forward_time)
    output=purifier.model(state,network_time)
    epsilon=output[:,:state.shape[1]]
    alpha=purifier.rev_vpsde.alphas_cumprod.to(state)
    index=network_time.clamp(0,len(alpha)-1)
    a=alpha[index].view(-1,1,1,1)
    return (state-(1-a).sqrt()*epsilon)/a.sqrt(),network_time


def records_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(args):
    overrides=[f'device=cuda:{args.gpu}']
    if getattr(args,'classifier',None):overrides.append('paths.base_classifier='+str(args.classifier))
    config=load_config(args.config,overrides)
    device=torch.device(f'cuda:{args.gpu}');torch.cuda.set_device(device)
    torch.set_num_threads(2)
    data=make_dataset(config,'val',full=True)
    pairs=PairedDataset(data,config['research_paired_trajectory']['adversarial_pairs'])
    clf,clf_info=load_classifier(config['paths']['base_classifier'],device,data.classes,
                                 expected_data=dataset_fingerprint(data),settings=config['classifier'])
    selected=split_validation(data, config['clean_preservation']['validation_split_salt'])
    indices=selected['diagnostic'] if args.part=='diagnostic' else selected['confirmation']
    if args.part=='a0':
        indices=[]
        groups={name:[] for name in data.classes}
        for i,row in enumerate(data.records):groups[row['class']].append(i)
        indices=[rows[0] for rows in groups.values()]
    # The original classifier correctness set is fixed for all purification arms.
    # Keep all samples; original-correct denominator is an extra, fixed subset.
    fixed=indices
    originally_correct={}
    with torch.no_grad():
        for i in indices:
            x,y,_=data[i];
            originally_correct[data.records[i]['output']]=int(clf(x[None].to(device)).argmax(1))==int(y)
    root=resolve_path(args.output);root.mkdir(parents=True,exist_ok=True)
    source={p.name:file_hash(p) for p in [Path(__file__),Path(__file__).with_name('paired_trajectory.py')]}
    split_record={'part':args.part,'indices':fixed,'ids':[data.records[i]['output'] for i in fixed],
        'full_validation':dataset_fingerprint(data),'originally_correct':originally_correct,
        'denominator_definition':'all samples; flip denominator restricted to original clean classifier correct',
        'classifier':clf_info,'stages':STAGES,'seeds':args.seeds,'batch_size':args.batch_size,
        'source':source,'sampling':config['purification'],'pair_manifest_sha256':file_hash(pairs.root/'manifest.json')}
    cohort_path=root/'cohort.json'
    if cohort_path.exists() and json.loads(cohort_path.read_text(encoding='utf-8'))!=split_record:
        raise ValueError('Run cohort/source/protocol changed; use a new output directory')
    (root/'config.resolved.yaml').write_text(__import__('yaml').safe_dump(config,allow_unicode=True),encoding='utf-8')
    atomic_json(root/'cohort.json',split_record)
    (root/'command.txt').write_text(__import__('subprocess').list2cmdline([sys.executable,*sys.argv]),encoding='utf-8')
    atomic_json(root/'environment.json',{'torch':str(torch.__version__),'cuda':torch.version.cuda,
                                       'gpu':torch.cuda.get_device_name(device),'device':str(device)})
    variants=getattr(args,'models',None) or CHECKPOINTS
    for variant,checkpoint in variants.items():
        checkpoint=resolve_path(checkpoint)
        info={'path':str(checkpoint),'sha256':file_hash(checkpoint)}
        output_root=root/variant;output_root.mkdir(exist_ok=True)
        for seed in args.seeds:
            manifest=output_root/f'{args.part}_{seed}.json'
            csv_path=manifest.with_suffix('.csv')
            if manifest.exists():
                previous=json.loads(manifest.read_text(encoding='utf-8'))
                if previous['checkpoint']!=info or previous['cohort_sha256']!=file_hash(root/'cohort.json'):
                    raise ValueError('Prior diagnostic identity differs')
                continue
            cfg,purifier,process,model_info=load_system(config,checkpoint,device)
            classifier=clf;classifier_info=clf_info
            rows=[];started=time.monotonic();error=0.;logit_error=0.
            journals=output_root/f'{args.part}_{seed}_batches';journals.mkdir(exist_ok=True)
            for start in range(0,len(fixed),args.batch_size):
                journal=journals/f'{start:05}.json'
                if journal.exists():
                    saved=json.loads(journal.read_text(encoding='utf-8'))
                    if saved['checkpoint']!=info:raise ValueError('Journal checkpoint differs')
                    if saved['cohort_sha256']!=file_hash(cohort_path):raise ValueError('Journal protocol differs')
                    error=max(error,saved['replay_error']);logit_error=max(logit_error,saved['logit_error'])
                    rows.extend(saved['rows']);continue
                batch_rows=[]
                chunk=fixed[start:start+args.batch_size]
                clean,adv,labels,ids=paired_batch(pairs,chunk,device)
                drive=sample_drive(purifier,clean,seed+start)
                clean_state=initial_state(purifier,clean,drive.noise)
                adv_state=initial_state(purifier,adv,drive.noise)
                with torch.no_grad():
                    cp=euler_states(purifier,clean_state,drive)
                    ap=euler_states(purifier,adv_state,drive)
                    if start==0:
                        original=purifier(clean,noise=drive.noise,brownian_entropy=drive.seed)
                        replay=output_image(purifier,cp[-1],clean.shape)
                        error=float((original-replay).abs().max())
                        if error>1e-5:raise ValueError(f'Path replay differs by {error}')
                        logit_error=float((clf(original)-clf(replay)).abs().max())
                        if not torch.equal(clf(original).argmax(1),clf(replay).argmax(1)):
                            raise ValueError('Replay classifier decisions differ')
                        original_adv=purifier(adv,noise=drive.noise,brownian_entropy=drive.seed)
                        replay_adv=output_image(purifier,ap[-1],adv.shape)
                        if (original_adv-replay_adv).abs().max()>1e-5:
                            raise ValueError('Adversarial replay differs')
                        if not torch.equal(clf(original_adv).argmax(1),clf(replay_adv).argmax(1)):
                            raise ValueError('Adversarial replay predictions differ')
                    for stage in STAGES:
                        state_index=min(stage,len(drive.times)-1)
                        state_time=drive.times[state_index]
                        ct,network_times=x0_estimate(purifier,cp[state_index],state_time)
                        at,_=x0_estimate(purifier,ap[state_index],state_time)
                        clean_est=output_image(purifier,ct,clean.shape)
                        adv_est=output_image(purifier,at,adv.shape)
                        if stage==120:
                            clean_est=output_image(purifier,cp[-1],clean.shape)
                            adv_est=output_image(purifier,ap[-1],adv.shape)
                        clean_logits=classifier(clean_est)
                        adv_logits=classifier(adv_est)
                        paired_rmse=(clean_est-adv_est).flatten(1).square().mean(1).sqrt()
                        for b,sid in enumerate(ids):
                            for case,image,target in [('clean',clean_est[b],clean[b]),('pgd10',adv_est[b],clean[b])]:
                                logits=clean_logits[b] if case=='clean' else adv_logits[b]
                                pred=int(logits.argmax())
                                label=int(labels[b])
                                others=logits.clone();others[label]=-torch.inf
                                margin=float(logits[label]-others.max())
                                batch_rows.append({'sample_id':sid,'seed':seed,'variant':variant,'case':case,
                                    'stage':stage,'solver_time':float(state_time),
                                    'network_timestep':int(network_times[b]),'prediction':pred,
                                    'label':label,'correct':int(pred==label),'margin_true_vs_other':margin,
                                    'original_correct':int(originally_correct[sid]),
                                    'paired_restoration_rmse':float(paired_rmse[b]),
                                    'current_state_mse':float((((cp if case=='clean' else ap)[state_index,b]+1)/2-target).square().mean()),
                                    'mae_clean':float((image-target).abs().mean()),
                                    'mse_clean':float((image-target).square().mean()),
                                    'perturbation_rmse':float((adv[b]-clean[b]).square().mean().sqrt()),
                                    'output_clipped_for_display':bool(image.min()<0 or image.max()>1)})
                        if start==0:
                            artifact=output_root/f'samples_{args.part}_{seed}_{stage:03}.npz'
                            np.savez_compressed(artifact,ids=np.array(ids),reference=clean.cpu().numpy(),
                                clean_estimate=clean_est.cpu().numpy(),adv_estimate=adv_est.cpu().numpy(),
                                clean_state=cp[state_index].cpu().numpy(),adv_state=ap[state_index].cpu().numpy())
                rows.extend(batch_rows)
                if any(not math.isfinite(float(r[k])) for r in batch_rows for k in
                       ('mse_clean','mae_clean','margin_true_vs_other','paired_restoration_rmse')):
                    raise FloatingPointError('Nonfinite intermediate diagnostic')
                atomic_json(journal,{'checkpoint':info,'rows':batch_rows,'replay_error':error,
                                    'logit_error':logit_error,'cohort_sha256':file_hash(cohort_path)})
                atomic_json(root/'progress.json',{'status':'running','variant':variant,'seed':seed,
                    'part':args.part,'completed_samples':min(start+len(chunk),len(fixed)),
                    'total_samples':len(fixed),'updated_at':time.time(),'pid':__import__('os').getpid()})
                print(f'{args.part} {variant} seed={seed} {min(start+len(chunk),len(fixed))}/{len(fixed)}',flush=True)
            records_write(csv_path,rows)
            report={'status':'completed','part':args.part,'variant':variant,'seed':seed,'count':len(fixed),
                'checkpoint':info,'model_info':model_info,'classifier':classifier_info,
                'cohort_sha256':file_hash(root/'cohort.json'),'stages':STAGES,
                'sampling':config['purification'],'paired_cache':{'manifest_sha256':file_hash(pairs.root/'manifest.json'),
                    'attack':pairs.manifest['recipe']['attack']},'replay_max_abs_error':error,
                'logits_max_abs_error':logit_error,
                'rows':len(rows),'csv_sha256':file_hash(csv_path),'seconds':time.monotonic()-started,
                'scope':'Fixed transfer PGD10; diagnostic stages estimate x0, stage 120 is actual sampler output.'}
            atomic_json(manifest,report)
            del purifier,process
            torch.cuda.empty_cache()
    summarize(root,args.part,args.seeds,variants)
    atomic_json(root/'progress.json',{'status':'completed','part':args.part,'updated_at':time.time()})


def summarize(root,part,seeds,variants=None):
    variants=variants or CHECKPOINTS
    summary=[]
    for name in variants:
        for seed in seeds:
            path=root/name/f'{part}_{seed}.csv'
            with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            ids=sorted({r['sample_id'] for r in rows})
            expected=json.loads((root/'cohort.json').read_text(encoding='utf-8'))['ids']
            if set(ids)!=set(expected) or len(rows)!=len(ids)*len(STAGES)*2:
                raise ValueError('Incomplete or duplicate diagnostic rows')
            flips=[];final=[]
            for sid in ids:
                subset=sorted([r for r in rows if r['sample_id']==sid and r['case']=='clean'],key=lambda r:int(r['stage']))
                outcome=stable_flip([bool(int(r['correct'])) for r in subset])
                outcome.update(sample_id=sid,original_correct=bool(int(subset[0]['original_correct'])),
                               final_correct=bool(int(subset[-1]['correct'])))
                flips.append(outcome);final.append(subset[-1])
            denominator=sum(r['original_correct'] for r in flips)
            summary.append({'model':name,'seed':seed,'count':len(ids),'original_correct':denominator,
                'clean_final_correct':sum(r['final_correct'] for r in flips),
                'clean_flipped_wrong':sum(r['original_correct'] and not r['final_correct'] for r in flips),
                'clean_rescued':sum(not r['original_correct'] and r['final_correct'] for r in flips),
                'stable_flip':sum(r['original_correct'] and r['stable_flip_stage'] is not None for r in flips),
                'final_only_flip':sum(r['original_correct'] and r['final_only_flip'] for r in flips),
                'flip_details':flips})
    atomic_json(root/'summary.json',{'part':part,'models':summary,'status':'completed',
                                    'scope':'frozen-model validation diagnosis; no test-set selection'})
    lines=['# 干净图误改诊断阶段结果','','| 模型 | 种子 | 总数 | 原图正确 | 净化后正确 | 原正确变错 | 原错救回 |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in summary:lines.append('| '+ ' | '.join(str(r[k]) for k in
        ['model','seed','count','original_correct','clean_final_correct','clean_flipped_wrong','clean_rescued'])+' |')
    (root/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plot_trajectories(root,part,seeds,variants)


def plot_trajectories(root,part,seeds,variants=None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,len(seeds),figsize=(6*len(seeds),4),squeeze=False)
    for ax,seed in zip(axes[0],seeds):
        for name in (variants or CHECKPOINTS):
            with (root/name/f'{part}_{seed}.csv').open(encoding='utf-8-sig',newline='') as f:
                rows=[r for r in csv.DictReader(f) if r['case']=='clean']
            med=[];low=[];high=[]
            for stage in STAGES:
                values=[float(r['mse_clean']) for r in rows if int(r['stage'])==stage]
                q=np.quantile(values,[.25,.5,.75]);low.append(q[0]);med.append(q[1]);high.append(q[2])
            line,=ax.plot(STAGES,med,label=name)
            ax.fill_between(STAGES,low,high,color=line.get_color(),alpha=.12)
        ax.set(title=f'Clean input, seed {seed}',xlabel='Completed Euler updates',ylabel='MSE to clean reference')
        ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'clean_error_trajectories.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/experiments/research/sar_structure/mstar_clean_preservation.yaml')
    p.add_argument('--output',required=True);p.add_argument('--part',choices=['a0','diagnostic','confirmation'],default='a0')
    p.add_argument('--seeds',nargs='+',type=int,default=[20261114]);p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--classifier',help='Override the pinned December classifier path on this machine')
    p.add_argument('--gpu',type=int,default=0);args=p.parse_args();run(args)


if __name__=='__main__':main()
