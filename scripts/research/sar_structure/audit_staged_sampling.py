"""Audit saved staged checkpoints; diagnostic controls are not benchmark results."""
from pathlib import Path
import argparse
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

import torch
from advpur.common.config import load_config, resolve_path
from advpur.common.models.classifier import load_classifier
from advpur.research.sar_structure.staged_restoration import (
    ConditionalUNet, MeanCorrectionHead, StagedRestorer, conditions, cosine_alpha_bar,
    decompose, make_network_input, masks, reconstruct, sample_stage,
)
from advpur.research.sar_structure.staged_evaluation import noises_for_ids, stage_noises
from advpur.research.sar_structure.staged_training import load_pairs


def image_metrics(output, observed, clean, classifier, labels):
    delta = output - observed
    target = clean - observed
    return dict(correct=int((classifier(output).argmax(1) == labels).sum()),
                count=len(output), edit_mae=float(delta.abs().mean()),
                edit_rmse=float(delta.square().mean().sqrt()), edit_max=float(delta.abs().max()),
                changed_fraction=float((delta.abs() > 1e-6).float().mean()),
                mse_to_clean=float((output-clean).square().mean()),
                correction_cosine=float(torch.nn.functional.cosine_similarity(
                    delta.flatten(1), target.flatten(1), dim=1).mean()))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--full-diagnostic', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cuda:1')
    torch.cuda.set_device(device)
    root, output = resolve_path(args.study_root), resolve_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    config = load_config(root/'config.resolved.yaml')
    cfg = config['staged_restoration']
    identity = json.loads((root/'identity.json').read_text(encoding='utf-8'))
    clf, info = load_classifier(config['paths']['base_classifier'], device, settings=config['classifier'])
    head = MeanCorrectionHead(cfg['mean_head']['hidden']).to(device).eval()
    head.load_state_dict(torch.load(root/'mean_head.pt', weights_only=True)['state_dict'])
    rows = list(csv.DictReader((root/'diagnostic/per_image.csv').open(encoding='utf-8-sig')))
    report = {'scope': 'diagnostic audit on the first saved eight images; not independent confirmation',
              'classifier': info, 'ema_initial_weight_after_2000': cfg['training']['ema_decay']**2000,
              'groups': {}, 'schedule': {}}
    alpha = cosine_alpha_bar(1000, device)
    report['schedule'] = {str(t): {'alpha_bar':float(alpha[t]),
        'eps_error_to_x0_gain':float(((1-alpha[t])/alpha[t]).sqrt())} for t in (0,100,500,900,999)}
    for variant in cfg['training']['variants']:
        example = torch.load(root/'diagnostic'/f'examples_pgd10_{variant}.pt', weights_only=True)
        clean, observed = example['clean'].to(device), example['observed'].to(device)
        ids = example['ids']
        lookup = {r['sample_id']: int(r['label']) for r in rows}
        labels = torch.tensor([lookup[sid] for sid in ids], device=device)
        model = ConditionalUNet(tuple(cfg['model']['channels']), cfg['model']['blocks_per_level']).to(device).eval()
        payload = torch.load(root/variant/'last.pt', map_location='cpu', weights_only=True)
        assert payload['variant'] == variant and payload['step'] == 2000
        assert payload['identity'] == torch.load(root/'mean_head.pt', weights_only=True)['identity']
        saved = example['states']['final'].to(device)
        result = {'ids':ids, 'saved_output':image_metrics(saved,observed,clean,clf,labels),
                  'input':image_metrics(observed,observed,clean,clf,labels), 'weights':{}}
        mu, detail = decompose(observed)
        true_mu, true_detail = decompose(clean)
        oracle = reconstruct(true_mu, detail + 2*cfg['epsilon']*((true_detail-detail)/(2*cfg['epsilon'])))
        result['oracle'] = image_metrics(oracle.clamp(0,1),observed,clean,clf,labels)
        result['oracle_max_error'] = float((oracle-clean).abs().max())
        cond = conditions(observed,cfg['epsilon'],mu+head(mu,detail,cfg['epsilon']))
        field = noises_for_ids(ids,20261114,device)
        target=(true_detail-detail)/(2*cfg['epsilon'])
        class OracleNoise(torch.nn.Module):
            def forward(self,inputs,t,stage):
                abar=alpha[t].view(-1,1,1,1)
                return (inputs[:,:3]-abar.sqrt()*target)/(1-abar).sqrt()
        first,_=masks(cond,variant)
        sampled=sample_stage(OracleNoise(),cond,first,None,alpha,steps=15,initial_noise=field)
        result['oracle_sampler_max_error']=float(((sampled-target)*first).abs().max())
        for kind in ('ema_state_dict','state_dict'):
            model.load_state_dict(payload[kind])
            restorer = StagedRestorer(head,model,cfg['epsilon'],15,1000,variant).eval()
            states = restorer(observed,stage_noises(cond,variant,field),return_states=True)
            measured = image_metrics(states['output'],observed,clean,clf,labels)
            measured['saved_max_difference'] = float((states['output']-saved).abs().max())
            measured['residual_saturation'] = float((states['residual'].abs()>.999).float().mean())
            target = (true_detail-detail)/(2*cfg['epsilon'])
            first,_ = masks(cond,variant)
            noise = field
            probes = {}
            for t in (0,100,500,900,999):
                noisy=first*(alpha[t].sqrt()*target+(1-alpha[t]).sqrt()*noise)
                times=torch.full((len(clean),),t,device=device,dtype=torch.long)
                pred=model(make_network_input(noisy,cond,first),times,torch.zeros_like(times))
                denom=first.sum()
                x0=(noisy-(1-alpha[t]).sqrt()*pred)/alpha[t].sqrt()
                probes[str(t)]={'noise_mse':float(((pred-noise)*first).square().sum()/denom),
                    'copy_noisy_state_noise_mse':float(((noisy-noise)*first).square().sum()/denom),
                    'x0_mse':float(((x0-target)*first).square().sum()/denom),
                    'clipped_x0_mse':float(((x0.clamp(-1,1)-target)*first).square().sum()/denom)}
            measured['first_stage_teacher_forced_probes']=probes
            result['weights'][kind]=measured
            print(variant,kind,json.dumps({k:v for k,v in measured.items() if k!='first_stage_teacher_forced_probes'}),flush=True)
        key='output.weight'
        result['output_weight_norms']={k:float(payload[k][key].norm()) for k in ('state_dict','ema_state_dict')}
        report['groups'][variant]=result
    if args.full_diagnostic:
        data,pairs=load_pairs(config,'val')
        partition=json.loads(resolve_path(cfg['evaluation']['validation_split']).read_text(encoding='utf-8'))
        ids=partition['ids']['diagnostic']
        positions={r['output']:i for i,r in enumerate(data.records)}
        totals=[]
        for variant in cfg['training']['variants']:
            model=ConditionalUNet(tuple(cfg['model']['channels']),cfg['model']['blocks_per_level']).to(device).eval()
            payload=torch.load(root/variant/'last.pt',map_location='cpu',weights_only=True)
            for kind in ('ema_state_dict','state_dict'):
                model.load_state_dict(payload[kind])
                restorer=StagedRestorer(head,model,cfg['epsilon'],15,1000,variant).eval()
                for seed in cfg['evaluation']['seeds']:
                    accum={}
                    for start in range(0,len(ids),8):
                        sids=ids[start:start+8]; batch=[pairs[positions[sid]] for sid in sids]
                        clean=torch.stack([r[0] for r in batch]).to(device)
                        adv=torch.stack([r[1] for r in batch]).to(device)
                        labels=torch.tensor([r[2] for r in batch],device=device)
                        field=noises_for_ids(sids,seed,device)
                        for case,observed in (('clean',clean),('pgd10',adv)):
                            mu,detail=decompose(observed)
                            cond=conditions(observed,cfg['epsilon'],mu+head(mu,detail,cfg['epsilon']))
                            out=restorer(observed,stage_noises(cond,variant,field))
                            m=image_metrics(out,observed,clean,clf,labels)
                            if case not in accum:accum[case]={k:0. for k in m}
                            for k,v in m.items():
                                accum[case][k]+=v if k in ('correct','count') else v*len(sids)
                    for case,m in accum.items():
                        for k in m:
                            if k not in ('correct','count'):m[k]/=len(ids)
                        totals.append(dict(group=variant,weights=kind,seed=seed,input=case,**m))
                    print('full',variant,kind,seed,accum['pgd10']['correct'],flush=True)
        report['full_diagnostic']=totals
    (output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
