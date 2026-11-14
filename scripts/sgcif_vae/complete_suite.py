"""Execute/resume the full SGCIF-VAE suite; attach verified existing training."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from advpur.methods.sgcif_vae.suite import Suite, load_plan

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--plan',default='configs/sgcif_vae/complete_suite.yaml')
    p.add_argument('--state',default='outputs/sgcif_vae/complete_suite/2026-11-14/state.json')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--adopt',action='append',default=[],metavar='MODEL=TRAINING_RUN')
    p.add_argument('--attach-pid',action='append',default=[],metavar='MODEL=PID')
    p.add_argument('--adopt-evaluation',action='append',default=[],metavar='JOB=RUN')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if args.dry_run:
        plan=load_plan(args.plan)
        print(json.dumps(plan,ensure_ascii=False,indent=2))
        raise SystemExit(0)
    import torch
    torch.set_num_threads(2)
    suite=Suite(args.plan,args.state,args.device)
    pids={key:int(value) for key,value in (item.split('=',1) for item in args.attach_pid)}
    for item in args.adopt:
        name,path=item.split('=',1);suite.adopt(name,path,pids.get(name))
    for item in args.adopt_evaluation:
        name,path=item.split('=',1);suite.adopt_evaluation(name,path)
    suite.execute()
