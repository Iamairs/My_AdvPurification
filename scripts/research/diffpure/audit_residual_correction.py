"""Controls for clean-response residual correction, beyond accuracy alone."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import torch
import torch.nn.functional as F
from advpur.common.models.classifier import load_classifier
from clean_curve_manifold import load_curves
from evaluate_clean_curve_predictor import CurveNet,features

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('trace',type=Path);p.add_argument('--model-dir',default='clean_curve_predictor');args=p.parse_args();trace=args.trace.resolve();root=trace/'spatial'/args.model_dir;ck=torch.load(root/'model.pt',weights_only=True);dev=torch.device('cuda');model=CurveNet(len(ck['levels'])).to(dev);model.load_state_dict(ck['state_dict']);model.eval();mean,std=ck['feature_mean'].to(dev),ck['feature_std'].to(dev);tm,ts=ck['target_mean'].cpu(),ck['target_std'].cpu();meta=json.loads((trace/'metadata.json').read_text(encoding='utf8'));main_root=trace.parents[3];cfg=meta['config'];cfg['paths']['base_classifier']=str((main_root/cfg['paths']['base_classifier']).resolve());clf,_=load_classifier(cfg['paths']['base_classifier'],dev,expected_classes=meta['classes']);clf.eval();out=root;rows=[];rng=torch.Generator().manual_seed(20261223)
 # Estimate the population-average clean residual from the training split only.
 qtr,_,_=load_curves(trace,'noise_scale_train','train','clean');qtr=qtr.squeeze(2);xtr=[]
 for mp in sorted((trace/'spatial/noise_scale_train').glob('maps_*.pt')):
  j=int(mp.stem.split('_')[1]);src=torch.load(trace/'spatial/trajectory_information'/f'train_{j:03d}.pt',weights_only=True);xtr.append(src['views']['clean']['x'])
 xtr=torch.cat(xtr);ptr=model((features(xtr).to(dev)-mean)/std).cpu()*ts+tm;pop=(qtr[:, -1]-ptr[:, -1]).mean(0,keepdim=True)
 for route in ('clean','pgd','autoattack'):
  q,ids,_=load_curves(trace,'noise_scale_mechanism','test',route);q=q.squeeze(2);xs=[];zs=[]
  for mp in sorted((trace/'spatial/noise_scale_mechanism').glob('maps_*.pt')):
   j=int(mp.stem.split('_')[1]);src=torch.load(trace/'spatial/trajectory_information'/f'test_{j:03d}.pt',weights_only=True);xs.append(src['views'][route]['x']);zs.append(src['views'][route]['z'])
  x,z=torch.cat(xs),torch.cat(zs);pred=model((features(x).to(dev)-mean)/std).cpu()*ts+tm;r=q[:,-1]-pred[:,-1];base=z.to(dev);lab=torch.tensor([meta['classes'].index(s.split('/')[1]) for s in ids],device=dev);d=F.interpolate(r[:,None].to(dev),size=(128,128),mode='bilinear',align_corners=False)/255
  perm=torch.randperm(len(r),generator=rng);sp=[]
  for i in range(len(r)):
   idx=torch.randperm(r[i].numel(),generator=rng);sp.append(r[i].flatten()[idx].view_as(r[i]))
  spatial=torch.stack(sp).to(dev);spatial=F.interpolate(spatial[:,None],size=(128,128),mode='bilinear',align_corners=False)/255
  controls={'native':torch.zeros_like(d),'per_image':d,'image_shuffle':d[perm],'pixel_shuffle':spatial,'train_mean_clean_residual':F.interpolate(pop[:,None].to(dev),size=(128,128),mode='bilinear',align_corners=False).expand_as(d)/255,'reverse_per_image':-d}
  for name,correction in controls.items():
   for gain in (0.25,0.35,0.5,1.0):
    y=(base-gain*correction).clamp(0,1); logits=clf(y);correct=(logits.argmax(1)==lab).float()
    rows.append({'route':route,'control':name,'gain':gain,'accuracy':float(correct.mean()),'mean_edit':float((y-base).flatten(1).square().mean(1).sqrt().mean()*255),'n':len(ids)})
 with (out/'residual_controls.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 import pandas as pd;print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
