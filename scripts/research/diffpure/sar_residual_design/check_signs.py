"""Offline MSTAR paired-input diagnostic only. No training or purification."""
from pathlib import Path
import argparse
import sys
import csv
import json
import numpy as np
import torch

SEEDS = (3600, 3601, 3602)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@torch.inference_mode()
def run(args):
    sys.path.insert(0, str(args.bundle.resolve()))
    from mstar_linear import load_model
    torch.set_num_threads(5)
    p = args.cache
    catalog = read(args.bundle / 'mstar_linear/catalog.json')
    assert catalog['dataset_version'] == 'mstar_soc_linear_v1_20261214'
    with np.load(p/'clean/split.npz') as f:
        ids = f['calibration_ids'][:100]
    assert len(set(ids.tolist())) == 100
    x = torch.from_numpy(np.load(p/'clean/images.npy', mmap_mode='r')[ids])
    y = torch.from_numpy(np.load(p/'clean/labels.npy')[ids]).long()
    groups = read(p/'manifest.json')['groups']
    output = []
    for name in ('resnet18', 'mobilenet_v1'):
        net = load_model(name)
        def logits(u):
            return torch.cat([net(b) for b in u.split(20)])
        lx = logits(x)
        def margin(l):
            own = l.gather(1, y[:,None])[:,0]
            return own - l.scatter(1, y[:,None], -torch.inf).amax(1)
        clean_margin = margin(lx)
        for attack in ('pgd_8_255','fgsm_8_255','autoattack_8_255'):
            folder = p/name/attack
            spec = next(i for i in groups if i['model']==name and i['condition']==attack)
            assert catalog['models'][name]['sha256'] in spec.values()
            with np.load(folder/'scores.npz') as f:
                rows = np.argsort(f['sample_ids'])[ids]
                assert np.array_equal(f['sample_ids'][rows], ids)
                assert np.array_equal(f['labels'][rows], y.numpy())
            a = torch.from_numpy(np.load(folder/'adv_images.npy', mmap_mode='r')[rows])
            eligible = (clean_margin>0) & (margin(logits(a))<0)
            delta = a-x
            assert delta.abs().max() < 8/255+1e-6
            half = delta/2
            # For both signs to be admissible, cap at the nearer endpoint.
            h = half.sign()*torch.minimum(half.abs(), torch.minimum(x,1-x))
            def measure(key,r,seed=None):
                z = x+r
                assert z.min() >= -1e-6 and z.max() <= 1+1e-6
                if key.startswith('sym'):
                    assert torch.allclose((z-x).abs(),h.abs(),atol=1e-7,rtol=0.)
                log = logits(z)
                m = margin(log)
                rmse = (z-x).flatten(1).square().mean(1).sqrt()*255
                output.append(dict(model=name, attack=attack, treatment=key, seed=seed,
                    n=int(eligible.sum()), correct=int((eligible & (m>0)).sum()),
                    rmse=round(float(rmse[eligible].mean()),6),
                    margin_drop=round(float((clean_margin-m)[eligible].mean()),6)))
            measure('half',half)
            measure('sym_aligned',h)
            measure('sym_opposite',-h)
            # Exact decomposition before clipping, on nonoverlapping linear-amplitude blocks.
            def blocks(t):
                return t.reshape(len(x),16,8,16,8).transpose(2,3).reshape(len(x),256,64)
            def image(t):
                return t.reshape(len(x),16,16,8,8).transpose(2,3).reshape_as(x)
            v = blocks(x)
            q = blocks(delta)
            def dot(a,b):
                return (a*b).sum(2,keepdim=True)
            power = v*dot(q,v)/dot(v,v).clamp_min(1e-12)
            shape = q-power
            assert torch.allclose(dot(shape,v),torch.zeros_like(dot(shape,v)),atol=1e-5)
            frac = power.square().sum((1,2))/q.square().sum((1,2)).clamp_min(1e-12)
            for key,part in [('power_only',power),('shape_only',shape)]:
                t=image(part)
                measure(key, (x+t).clamp(0,1)-x)
                output[-1]['power_fraction']=round(float(frac[eligible].mean()),6)
            for seed in SEEDS:
                for width in (8,1):
                    gen=torch.Generator().manual_seed(seed)
                    s=torch.randint(0,2,(len(x),1,128//width,128//width),generator=gen)*2-1
                    s=s.repeat_interleave(width,2).repeat_interleave(width,3)
                    measure('sym_block' if width==8 else 'sym_pixel',s*h,seed)
            print(name,attack,[(r['treatment'],r['correct'],r['rmse'],r['margin_drop']) for r in output[-9:]],flush=True)
    with args.out.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=[*output[0],'power_fraction'])
        writer.writeheader()
        writer.writerows(output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
