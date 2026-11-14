"""Bounded real-data training preflight; never creates a formal trained checkpoint."""
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'))
import torch

from advpur.common.artifacts import atomic_json, seed_everything
from advpur.common.config import load_config, resolve_path
from advpur.common.data import make_dataset, make_loader, dataset_fingerprint
from advpur.methods.sgcif_vae.model import build_model
from advpur.methods.sgcif_vae.losses import Objective
from advpur.methods.sgcif_vae.source import modules, provenance


def profile(config, *, batch_size, batches, device):
    if batch_size < 2 or batches < 1:
        raise ValueError('Use batch>=2 and at least one bounded batch')
    torch.set_num_threads(int(config.get('cpu_threads', 4)))
    seed_everything(int(config['seed']))
    torch.backends.cudnn.deterministic = True
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('This preflight measures the local CUDA training configuration')
    report = {'purpose': 'hardware_preflight_only_not_formal_training', 'status': 'running',
              'device': torch.cuda.get_device_name(device), 'batch_size': batch_size,
              'model': config['sgcif_vae']['model'], 'variant': config['sgcif_vae']['objective_settings'],
              'config_source': config['config_source'], 'source': provenance(),
              'batches_requested': batches, 'batches': [], 'stage': 'initialization'}
    free, total = torch.cuda.mem_get_info(device)
    report.update(initial_free_cuda_bytes=free, total_cuda_bytes=total)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    try:
        data = make_dataset(config, 'train')
        report['data'] = dataset_fingerprint(data)
        model = build_model(config['sgcif_vae']['model'], data.classes).to(device)
        settings = config['sgcif_training']
        optimizer = torch.optim.Adam(model.parameters(), lr=float(settings['lr']), betas=tuple(settings['betas']))
        objective = Objective(config['sgcif_vae']['objective_settings'], config['sgcif_vae']['model']['z'])
        generator = torch.Generator().manual_seed(int(config['seed'])+1)
        loader = make_loader(data, {'batch_size': batch_size, 'workers': 0}, shuffle=True, generator=generator)
        for index, (images, labels, ids) in enumerate(loader):
            if index >= batches:
                break
            x, y = images.to(device), labels.to(device)
            torch.cuda.synchronize(device)
            begin = time.perf_counter()
            report['stage'] = 'pgd10_full_chain'
            print(json.dumps({'batch': index, 'stage': report['stage'], 'batch_size': len(x)}), flush=True)
            attack = settings['attack']
            adversarial = modules().pgd.pgd(x, y, model, eps=float(attack['epsilon']),
                                           epochs=int(attack['steps']), device=device).detach()
            torch.cuda.synchronize(device)
            attack_seconds = time.perf_counter()-begin
            report['stage'] = 'training_forward'
            print(json.dumps({'batch': index, 'stage': report['stage'], 'attack_seconds': attack_seconds}), flush=True)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, logits = objective(model, x, adversarial, y)
            report['stage'] = 'training_backward'
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError('Non-finite training gradient')
            report['stage'] = 'optimizer_step'
            optimizer.step()
            torch.cuda.synchronize(device)
            item = {'batch': index, 'count': len(x), 'seconds': time.perf_counter()-begin,
                    'attack_seconds': attack_seconds, 'losses': objective.last,
                    'sample_ids': list(ids), 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device)}
            report['batches'].append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
            # Match train.py's tensor lifetimes, including the TR auxiliary logits
            # that remain alive until the next iteration assigns its new output.
        report.update(status='passed', stage='finished')
    except (torch.OutOfMemoryError, RuntimeError, FloatingPointError) as error:
        report.update(status='out_of_memory' if isinstance(error, torch.OutOfMemoryError) else 'failed',
                      error_type=type(error).__name__, error=str(error))
    finally:
        report.update(elapsed_seconds=time.perf_counter()-started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/sgcif_vae/mstar_at.yaml')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--batches', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = profile(load_config(args.config), batch_size=args.batch_size, batches=args.batches, device=args.device)
    atomic_json(resolve_path(args.output), result)
    print('PREFLIGHT_REPORT='+str(resolve_path(args.output)), flush=True)
    print(json.dumps({key: result[key] for key in ('status', 'stage', 'elapsed_seconds', 'peak_allocated_bytes')}), flush=True)
    raise SystemExit(0 if result['status'] == 'passed' else 2)
