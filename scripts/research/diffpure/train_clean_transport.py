"""Learn the normal final DiffPure transport from clean images only."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from clean_curve_manifold import load_curves
from evaluate_clean_curve_predictor import features

class TransportNet(nn.Module):
    def __init__(self, channels):
        super().__init__(); blocks=[nn.Conv2d(channels,32,3,padding=1),nn.SiLU()]
        for d in (1,2,4,2,1): blocks += [nn.Conv2d(32,32,3,padding=d,dilation=d),nn.SiLU()]
        blocks += [nn.Conv2d(32,1,1)]; self.net=nn.Sequential(*blocks)
    def forward(self,x): return self.net(x).tanh()*0.1

def load(trace, tag, split, route):
    q,ids,_=load_curves(trace,tag,split,route); q=q.squeeze(2)
    xs=[]; zs=[]
    for mp in sorted((trace/"spatial"/tag).glob("maps_*.pt")):
        start=int(mp.stem.split("_")[1]); pack=torch.load(trace/"spatial/trajectory_information"/f"{split}_{start:03d}.pt",weights_only=True)
        xs.append(pack["views"][route]["x"]); zs.append(pack["views"][route]["z"])
    x,z=torch.cat(xs),torch.cat(zs)
    target=F.avg_pool2d(z-x,4)
    return torch.cat((features(x),q),1), target, ids

def main():
    p=argparse.ArgumentParser();p.add_argument("trace",type=Path);p.add_argument("--steps",type=int,default=3000);p.add_argument("--input-only",action="store_true");args=p.parse_args();trace=args.trace.resolve()
    x,y,ids=load(trace,"noise_scale_train","train","clean"); dev=torch.device("cuda"); x=x.to(dev);y=y.to(dev)
    if args.input_only: x=x[:,:6]
    stats=(x.mean((0,2,3),keepdim=True),x.std((0,2,3),keepdim=True).clamp_min(1e-5)); x=(x-stats[0])/stats[1]
    torch.manual_seed(6301); net=TransportNet(x.shape[1]).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.002);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.0002);rng=torch.Generator().manual_seed(6301); start=time.monotonic()
    for i in range(args.steps):
        ix=torch.randint(len(x),(24,),generator=rng);loss=(net(x[ix])-y[ix]).square().mean();opt.zero_grad(set_to_none=True);loss.backward();opt.step();sch.step()
        if i==0 or (i+1)%500==0:print({'step':i+1,'loss':float(loss),'seconds':round(time.monotonic()-start,1)},flush=True)
    out=trace/("spatial/clean_transport_input_only" if args.input_only else "spatial/clean_transport");out.mkdir(exist_ok=False);torch.save({'state_dict':net.state_dict(),'mean':stats[0].cpu(),'std':stats[1].cpu(),'in_channels':x.shape[1]},out/"model.pt");(out/"protocol.json").write_text(json.dumps({'fit':'clean train only','steps':args.steps,'n':len(ids),'input_only':args.input_only},indent=2),encoding='utf8')

if __name__=='__main__':main()
