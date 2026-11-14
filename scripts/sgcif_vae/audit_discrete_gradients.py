"""Finite differences and discrete-selection changes; not an accuracy experiment."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
import torch

from advpur.common.artifacts import atomic_json, seed_everything
from advpur.common.config import load_config, resolve_path
from advpur.common.data import make_dataset,dataset_fingerprint
from advpur.methods.factory import make_system


def audit(config):
    torch.set_num_threads(2);seed_everything(config['seed'])
    data=make_dataset(config,'test',full=True)
    model,info=make_system(config,torch.device('cpu'),data.classes,dataset_fingerprint(data))
    model.double()
    selected=[]
    for label in range(len(data.classes)):
        selected.append(next(i for i,r in enumerate(data.records) if data.class_to_idx[r['class']]==label))
    graphs=[]
    def capture(module,args):
        value=args[0].detach()
        graphs.append((value@value.transpose(-1,-2)).topk(module.k,dim=-1).indices.clone())
    handles=[block.register_forward_pre_hook(capture) for block in model.net.encoder.blocks]
    patchifier=model.net.encoder.patchifier
    def evaluate(value):
        graphs.clear()
        logits=model(value)
        p=patchifier.patch_size
        centers=value.unfold(2,p,1).unfold(3,p,1)[:,:,:,:,p//2,p//2].flatten(1)
        top=centers.topk(patchifier.num_patches,dim=1)
        return logits,top.indices.detach().clone(),tuple(graphs),centers.detach(),top.values.detach()
    def same(a,b):
        return torch.equal(a[0],b[0]) and all(torch.equal(x,y) for x,y in zip(a[1],b[1]))
    records=[]
    try:
        for index in selected:
            image,label,sid=data[index]
            x=image[None].double().requires_grad_()
            logits,patches,graph,centers,values=evaluate(x)
            other=logits.detach().clone();other[:,label]=-torch.inf
            target=int(other.argmax(1))
            margin=logits[0,target]-logits[0,label]
            gradient=torch.autograd.grad(margin,x)[0]
            if not torch.isfinite(logits).all() or not torch.isfinite(gradient).all():
                raise FloatingPointError('Non-finite native source in gradient audit')
            torch.manual_seed(666+index)
            direction=torch.randint(0,2,x.shape,dtype=torch.int64).double()*2-1
            direction*=((x.detach()>.05)&(x.detach()<.95))
            direction/=direction.norm().clamp_min(1e-12)
            analytic=float((gradient*direction).sum())
            finite=[]
            with torch.no_grad():
                for step in (.1,.01,.001,.0001):
                    raw_plus,raw_minus=x+step*direction,x-step*direction
                    plus=raw_plus.clamp(0,1);minus=raw_minus.clamp(0,1)
                    a,pa,ga,_,_=evaluate(plus);b,pb,gb,_,_=evaluate(minus)
                    numerical=float(((a[0,target]-a[0,label])-(b[0,target]-b[0,label]))/(2*step))
                    finite.append({'step_l2':step,'analytic':analytic,'finite_difference':numerical,
                        'relative_error':abs(numerical-analytic)/max(abs(analytic),abs(numerical),1e-10),
                        'same_discrete_branch':same((patches,graph),(pa,ga)) and same((patches,graph),(pb,gb)),
                        'clipped':not(torch.equal(plus,raw_plus) and torch.equal(minus,raw_minus))})
                noise=torch.empty_like(x).uniform_(-8/255,8/255)
                _,pn,gn,_,_=evaluate((x+noise).clamp(0,1))
            a=set(patches.flatten().tolist());b=set(pn.flatten().tolist())
            record={'sample_id':sid,'label':label,'gradient_norm':float(gradient.norm()),
                    'cutoff_tie_count':int(centers.eq(values[:,-1:]).sum()),
                    'uniform_noise_patch_jaccard':len(a&b)/len(a|b),
                    'uniform_noise_same_branch':same((patches,graph),(pn,gn)),'finite_differences':finite}
            records.append(record);print(json.dumps(record),flush=True)
    finally:
        for handle in handles:handle.remove()
    return {'format':'sgcif_vae_discrete_gradient_audit_v1','passed':True,'count':len(records),
            'scope':'one fixed sample per class; batch1 FP64 numerical diagnostic, not formal FP32 robustness',
            'checkpoint_sha256':info['classifier']['sha256'],'manifest_sha256':data.manifest_sha256,
            'interpretation':'Finite differences on changed top-k/neighbor branches need not equal branchwise autograd. This audit does not certify absence of gradient masking.',
            'records':records}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    args=p.parse_args()
    config=load_config(args.config,['sgcif_vae.checkpoint='+args.checkpoint])
    result=audit(config);atomic_json(resolve_path(args.output),result)
