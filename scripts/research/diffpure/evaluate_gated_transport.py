"""Combine clean-response anomaly score with clean-only transport correction."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import torch
import torch.nn.functional as F
from advpur.common.models.classifier import load_classifier
from clean_curve_manifold import load_curves
from evaluate_clean_curve_predictor import CurveNet,features
from train_clean_transport import TransportNet

@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('trace',type=Path);args=p.parse_args();trace=args.trace.resolve();dev=torch.device('cuda');meta=json.loads((trace/'metadata.json').read_text(encoding='utf8'));main_root=trace.parents[3];cfg=meta['config'];cfg['paths']['base_classifier']=str((main_root/cfg['paths']['base_classifier']).resolve());clf,_=load_classifier(cfg['paths']['base_classifier'],dev,expected_classes=meta['classes']);clf.eval()
 ck=torch.load(trace/'spatial/clean_curve_predictor/model.pt',weights_only=True);curve=CurveNet(len(ck['levels'])).to(dev);curve.load_state_dict(ck['state_dict']);curve.eval();fm,fs=ck['feature_mean'].to(dev),ck['feature_std'].to(dev);tm,ts=ck['target_mean'].cpu(),ck['target_std'].cpu()
 tk=torch.load(trace/'spatial/clean_transport/model.pt',weights_only=True);trans=TransportNet(tk['in_channels']).to(dev);trans.load_state_dict(tk['state_dict']);trans.eval();xm,xs=tk['mean'].to(dev),tk['std'].to(dev)
 def route(split,tag,route):
  q,ids,_=load_curves(trace,tag,split,route);q=q.squeeze(2);xs_=[];zs_=[]
  for mp in sorted((trace/'spatial'/tag).glob('maps_*.pt')):
   j=int(mp.stem.split('_')[1]);src=torch.load(trace/'spatial/trajectory_information'/f'{split}_{j:03d}.pt',weights_only=True);xs_.append(src['views'][route]['x']);zs_.append(src['views'][route]['z'])
  x,z=torch.cat(xs_),torch.cat(zs_);pred=curve((features(x).to(dev)-fm)/fs).cpu()*ts+tm;score=(q[:,-1]-pred[:,-1]).double().square().mean((1,2)).sqrt();inp=torch.cat((features(x),q),1)[:,:tk['in_channels']];corr=trans((inp.to(dev)-xm)/xs).cpu();return x.to(dev),z.to(dev),corr.to(dev),score.to(dev),ids
 val=route('val','noise_scale_val','clean');p90,p95,p99=[torch.quantile(val[3],q).item() for q in (.90,.95,.99)];print('thresholds',p90,p95,p99);rows=[]
 for route_name in ('clean','pgd','autoattack'):
  x,z,corr,score,ids=route('test','noise_scale_mechanism',route_name);labels=torch.tensor([meta['classes'].index(s.split('/')[1]) for s in ids],device=dev);base=(clf(z).argmax(1)==labels).float().mean();raw=(clf(x).argmax(1)==labels).float().mean()
  for lo,hi,label in ((p90,p99,'p90_p99'),(p95,p99,'p95_p99')):
   gate=((score-lo)/(hi-lo+1e-12)).clamp(0,1).float().view(-1,1,1,1)
  corr=F.interpolate(corr,size=(128,128),mode='bilinear',align_corners=False)
  for gain in (.5,1.,1.25):
    out=(z+gain*gate*corr).clamp(0,1);acc=(clf(out).argmax(1)==labels).float().mean();rows.append({'route':route_name,'gate':label,'gain':gain,'accuracy':float(acc),'raw':float(raw),'base':float(base),'mean_gate':float(gate.mean()),'edit_rms':float((gain*gate*corr).flatten(1).square().mean(1).sqrt().mean()*255)})
 out=trace/'spatial/clean_transport'
 with (out/'gated_evaluation.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 import pandas as pd;print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
