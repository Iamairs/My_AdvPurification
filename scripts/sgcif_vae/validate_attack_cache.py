"""Validate optional attack-only caches on the current checkpoint and device."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import torch
from torch.nn import functional as F

from advpur.common.artifacts import atomic_json, file_hash, seed_everything
from advpur.common.config import load_config, resolve_path, ROOT
from advpur.common.data import make_dataset, dataset_fingerprint
from advpur.methods.factory import make_system
from advpur.methods.sgcif_vae.attack_cache import EncodedCohort, DeterministicVJPCache, _frozen_eval
from advpur.methods.sgcif_vae.attacks import FixedCompanions


def validate(config, device):
    device=torch.device(device)
    torch.set_num_threads(int(config.get('cpu_threads',4)))
    seed_everything(config['seed'])
    data=make_dataset(config,'test',full=True)
    system,info=make_system(config,device,data.classes,dataset_fingerprint(data))
    n=int(config['evaluation']['batch_size'])
    groups=[list(range(min(n,len(data))))]
    remainder=len(data)%n or n
    last=list(range(len(data)-remainder,len(data)))
    if last!=groups[0]: groups.append(last)
    if n!=1: groups.append([0])
    rows=[]
    encoded_valid=vjp_valid=True
    for indices in groups:
        items=[data[i] for i in indices]
        cohort=torch.stack([r[0] for r in items]).to(device)
        labels=torch.tensor([r[1] for r in items],device=device)
        prepared=EncodedCohort(system,cohort)
        for target in sorted({0,len(indices)//2,len(indices)-1}):
            for perturb in (False,True):
                x=cohort[target:target+1].clone()
                if perturb: x=(x+torch.empty_like(x).uniform_(-8/255,8/255)).clamp(0,1)
                x.requires_grad_()
                reference=FixedCompanions(system,cohort,target)
                a=reference(x)
                label=labels[target:target+1]
                def margin(logits):
                    other=logits.masked_fill(F.one_hot(label,logits.shape[1]).bool(),-torch.inf).amax(1)
                    return (other-logits.gather(1,label[:,None]).squeeze(1)).sum()
                ga=torch.autograd.grad(F.cross_entropy(a,label),x,retain_graph=True)[0]
                gam=torch.autograd.grad(margin(a),x)[0]
                b=prepared.target(target)(x)
                gb=torch.autograd.grad(F.cross_entropy(b,label),x,retain_graph=True)[0]
                gbm=torch.autograd.grad(margin(b),x)[0]
                relative=float((ga-gb).norm()/ga.norm().clamp_min(1e-12))
                margin_relative=float((gam-gbm).norm()/gam.norm().clamp_min(1e-12))
                same=bool(a.argmax(1).eq(b.argmax(1)).all())
                if not torch.isfinite(ga).all() or not torch.isfinite(gam).all():
                    raise FloatingPointError('Non-finite original source gradient during cache validation')
                valid=bool(torch.allclose(a,b,rtol=2e-4,atol=2e-5) and torch.isfinite(gb).all() and torch.isfinite(gbm).all()
                           and max(relative,margin_relative)<.005 and same)
                encoded_valid &= valid
                cache=DeterministicVJPCache(reference,lambda: _frozen_eval(system))
                with torch.no_grad():
                    torch.testing.assert_close(cache(x),a.detach(),rtol=2e-4,atol=2e-5)
                vjp_errors=[]
                for loss_kind in ('ce','ce','ce','margin','margin','margin'):
                    c=cache(x)
                    loss=F.cross_entropy(c,label) if loss_kind=='ce' else margin(c)
                    expected=ga if loss_kind=='ce' else gam
                    gc=torch.autograd.grad(loss,x)[0]
                    vjp_errors.append(float((expected-gc).norm()/expected.norm().clamp_min(1e-12)))
                    vjp_valid &= bool(torch.isfinite(gc).all() and torch.allclose(a,c,rtol=2e-4,atol=2e-5) and vjp_errors[-1]<.005)
                row={'cohort_size':len(indices),'target':target,'perturbed':perturb,'logit_max_abs':float((a-b).abs().max()),
                     'encoded_gradient_relative_l2':relative,'same_prediction':same,'encoded_valid':valid,
                     'encoded_margin_gradient_relative_l2':margin_relative,'native_margin_gradient_norm':float(gam.norm()),
                     'native_vjp_relative_l2':max(vjp_errors),'native_gradient_norm':float(ga.norm())}
                rows.append(row)
                print(json.dumps(row),flush=True)
    return {'format':'sgcif_vae_attack_cache_validation_v1','purpose':'numerical parity only, not robustness evaluation',
            'checkpoint_sha256':info['classifier']['sha256'],'output_order':system.output_order.tolist(),
            'manifest_sha256':data.manifest_sha256,'device':str(device),'torch':str(torch.__version__),
            'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu',
            'cache_source_sha256':file_hash(ROOT/'src/advpur/methods/sgcif_vae/attack_cache.py'),
            'tested_losses':['ce','margin'],
            'tested_modes':['no_grad','grad'],
            'tested_cohort_sizes':sorted({len(group) for group in groups}),
            'source':info['source'],'encoded_companions_valid':bool(encoded_valid),
            'deterministic_vjp_valid':bool(vjp_valid),'passed':bool(vjp_valid),'records':rows}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    config=load_config(args.config,[f'sgcif_vae.checkpoint={args.checkpoint}',f'evaluation.batch_size={args.batch_size}'])
    result=validate(config,args.device)
    atomic_json(resolve_path(args.output),result)
    print(json.dumps({k:result[k] for k in ('passed','encoded_companions_valid','deterministic_vjp_valid')},ensure_ascii=False))
    raise SystemExit(0 if result['passed'] else 2)
