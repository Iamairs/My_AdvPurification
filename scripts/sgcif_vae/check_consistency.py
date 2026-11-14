"""Numerically compare fixed upstream source and project adapter. No dataset required."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
from advpur.common.artifacts import atomic_json
from advpur.common.config import resolve_path
from advpur.methods.sgcif_vae.consistency import check_consistency

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--smoke', action='store_true', help='Reduced d8/z16 for quick workflow tests')
    parser.add_argument('--output', default='outputs/sgcif_vae/consistency/report.json')
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    report = check_consistency(device=args.device, **({'d': 8, 'z': 16} if args.smoke else {}))
    atomic_json(resolve_path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
