"""Train/evaluate the staged SAR residual-diffusion research proposal."""
from pathlib import Path
import argparse
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))

from advpur.common.config import load_config,resolve_path
from advpur.research.sar_structure.staged_training import train_study
from advpur.research.sar_structure.staged_evaluation import evaluate_study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('train','evaluate','smoke','smoke-evaluate'))
    parser.add_argument('--config',default='configs/experiments/research/sar_structure/mstar_staged_restoration.yaml')
    parser.add_argument('--output',default='outputs/diffpure/research_staged_restoration/2026-12-13/smoke')
    parser.add_argument('--study-root')
    parser.add_argument('--resume',action='store_true',help='Resume a matching training run')
    parser.add_argument('--limit',type=int,help='Limit evaluation to an initial number of samples')
    parser.add_argument('--set',action='append',default=[])
    args=parser.parse_args()
    config=load_config(args.config,args.set)
    import torch
    torch.set_num_threads(int(config.get('cpu_threads',4)))
    device=torch.device(config['device'])
    if device.type=='cuda':torch.cuda.set_device(device)
    if args.mode in {'train','smoke'}:
        report=train_study(config,resolve_path(args.output),device,smoke=args.mode=='smoke',resume=args.resume)
        print(report['status'],report['variants'])
    else:
        if not args.study_root:parser.error('evaluate mode requires --study-root')
        if args.limit is not None and args.mode != 'smoke-evaluate':
            parser.error('--limit is restricted to smoke-evaluate mode')
        report=evaluate_study(config,resolve_path(args.study_root),resolve_path(args.output),device,
                              smoke=args.mode=='smoke-evaluate',limit=args.limit)
        print(report)


if __name__=='__main__':main()
