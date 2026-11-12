"""Record real-model full-SDE adjoint gradients; this is not a robustness metric."""
from pathlib import Path
import argparse
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from advpur.common.artifacts import Run, choose_device, seed_everything
from advpur.common.config import load_config
from advpur.common.data import make_dataset, dataset_fingerprint
from advpur.methods.factory import make_system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiments/diffpure/cifar10_sde.yaml')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--eot', type=int, default=2)
    args = parser.parse_args()
    if args.eot < 2:
        parser.error('Use at least two fresh draws to inspect stochastic gradients')
    config = load_config(args.config, [f'device={args.device}', 'cpu_threads=2'])
    if config['method'] != 'diffpure' or config['purification']['sampler'] != 'sde':
        parser.error('This diagnostic requires the DiffPure SDE configuration')
    torch.set_num_threads(2)
    seed_everything(config['seed'])
    device = choose_device(args.device)
    with Run(config, 'check_input_gradient') as run:
        data = make_dataset(config, 'test')
        fingerprint = dataset_fingerprint(data)
        run.record('data', fingerprint)
        system, info = make_system(config, device, data.classes, fingerprint)
        run.record('models', info)
        image, label, sample_id = data[0]
        image = image.unsqueeze(0).to(device).requires_grad_(True)
        target = torch.tensor([label], device=device)
        gradients, logits_list, losses = [], [], []
        started = time.perf_counter()
        for draw in range(args.eot):
            logits = system(image)
            loss = F.cross_entropy(logits, target)
            gradient = torch.autograd.grad(loss, image)[0]
            if not torch.isfinite(gradient).all() or gradient.norm() == 0:
                raise AssertionError('Full-chain input gradient is non-finite or zero')
            gradients.append(gradient.detach().cpu())
            logits_list.append(logits.detach().cpu())
            losses.append(float(loss.detach()))
            run.log(draw=draw, gradient_l2=float(gradient.norm()), loss=losses[-1])
        average = torch.stack(gradients).mean(0)
        if not torch.isfinite(average).all() or average.norm() == 0:
            raise AssertionError('EOT mean gradient is non-finite or zero')
        result = {'sample_id': sample_id, 'label': label, 'draws': args.eot,
                  'nominal_nfe_per_draw': system.purifier.nfe,
                  'mean_gradient_l2': float(average.norm()),
                  'gradient_draws_differ': not torch.equal(gradients[0], gradients[1]),
                  'seconds': time.perf_counter()-started,
                  'scope': 'One real input, full configured SDE, fresh draws; no attack or robustness accuracy. Adjoint gradient is the upstream numerical approximation, not a proof of exact discretized gradients.'}
        run.checkpoint('input_gradient', {'image': image.detach().cpu(), 'label': label,
                       'gradients': gradients, 'logits': logits_list, 'losses': losses})
        run.record('gradient_diagnostic', result)
        print(result, flush=True)


if __name__ == '__main__':
    main()
