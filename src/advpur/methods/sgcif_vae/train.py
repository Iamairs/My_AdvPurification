from __future__ import annotations

import torch

from ...common.artifacts import file_hash
from ...common.config import resolve_path
from ...common.data import make_dataset, make_loader, dataset_fingerprint
from ...common.training.state import cpu_state, rng_state, restore_rng, validate_resume_config
from .checkpoint import FORMAT
from .losses import Objective
from .model import build_model
from .source import modules, provenance


def train(config, run, device):
    cfg, settings = config['sgcif_vae'], config['sgcif_training']
    train_data, val = make_dataset(config, 'train'), make_dataset(config, 'val')
    train_fp, val_fp = dataset_fingerprint(train_data), dataset_fingerprint(val)
    run.record('data_train', train_fp)
    run.record('data_val', val_fp)
    source = provenance()
    run.record('source', source)
    batch_size = int(settings['batch_size'])
    if len(train_data) % batch_size == 1:
        raise ValueError('Training would end with a singleton batch: adjust the explicit batch size/subset; no samples are silently dropped')
    net = build_model(cfg['model'], train_data.classes).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=float(settings['lr']), betas=tuple(settings['betas']))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(settings['lr_step']), gamma=float(settings['lr_gamma']))
    objective = Objective(cfg['objective_settings'], int(cfg['model']['z']))
    # Original seed helper requests deterministic cuDNN; do the same without forcing
    # deterministic-algorithm exceptions on unrelated existing project methods.
    torch.backends.cudnn.deterministic = True
    epochs, start, best, best_epoch = int(settings['epochs']), 0, -1., 0
    if settings.get('resume'):
        path = resolve_path(settings['resume'])
        saved = torch.load(path, map_location='cpu', weights_only=True)
        validate_resume_config(saved, config, ['sgcif_training'])
        if saved.get('format') != FORMAT or saved['source'] != source:
            raise ValueError('Training resume format/source mismatch')
        if saved['model_settings'] != cfg['model'] or saved['objective_settings'] != cfg['objective_settings']:
            raise ValueError('Training resume model/objective changed')
        if saved['data_fingerprint'] != train_fp or saved['validation_fingerprint'] != val_fp:
            raise ValueError('Training resume dataset/split/content changed')
        if saved['classes'] != train_data.classes:
            raise ValueError('Training resume class order changed')
        net.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        restore_rng(saved['rng'])
        start, best, best_epoch = saved['epoch'], saved['best_validation_accuracy'], saved['best_epoch']
        inherited_best = path.parent/'best.pt'
        if inherited_best.is_file():
            earlier = torch.load(inherited_best, map_location='cpu', weights_only=True)
            if (earlier.get('format') != FORMAT or earlier['source'] != source or earlier['epoch'] != best_epoch or
                earlier['data_fingerprint'] != train_fp or earlier['objective_settings'] != cfg['objective_settings'] or
                earlier['best_validation_accuracy'] != best):
                raise ValueError('Resume best checkpoint provenance mismatch')
            run.checkpoint('best', earlier)
        run.record('resume', {'path': str(path), 'sha256': file_hash(path), 'epoch': start})
    if epochs <= start:
        raise ValueError('Training epochs must exceed resumed epoch')
    loader_settings = {'batch_size': batch_size, 'workers': config.get('workers', 0), 'pin_memory': device.type == 'cuda'}
    attack = settings['attack']
    validation_attack = settings['validation_attack']
    for epoch in range(start + 1, epochs + 1):
        generator = torch.Generator().manual_seed(int(config['seed']) + epoch)
        totals, correct, count = {}, 0, 0
        for images, labels, _ in make_loader(train_data, loader_settings, shuffle=True, generator=generator):
            x, y = images.to(device), labels.to(device)
            # Use the actual released PGD (final iterate, eps/steps, CE, eval mode).
            xa = modules().pgd.pgd(x, y, net, eps=float(attack['epsilon']), epochs=int(attack['steps']), device=device).detach()
            net.train()
            optimizer.zero_grad(set_to_none=True)
            loss, logits = objective(net, x, xa, y)
            loss.backward()
            for parameter in net.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise FloatingPointError('Non-finite SGCIF-VAE training gradient')
            optimizer.step()  # no unreported clipping, AMP, augmentation or extra CE
            for key, value in objective.last.items():
                totals[key] = totals.get(key, 0.) + value * len(y)
            correct += int(logits.detach().argmax(1).eq(y).sum())
            count += len(y)
        net.eval()
        vc, vr, vn = 0, 0, 0
        for images, labels, _ in make_loader(val, {'batch_size': int(settings['validation_batch_size']), 'workers': config.get('workers', 0)}):
            x, y = images.to(device), labels.to(device)
            with torch.no_grad():
                vc += int(net(x)[0].argmax(1).eq(y).sum())
            xa = modules().pgd.pgd(x, y, net, eps=float(validation_attack['epsilon']), epochs=int(validation_attack['steps']), device=device).detach()
            with torch.no_grad():
                vr += int(net(xa)[0].argmax(1).eq(y).sum())
            vn += len(y)
        accuracy = vr/vn
        improved = accuracy > best
        if improved:
            best, best_epoch = accuracy, epoch
        scheduler.step()
        run.log(epoch=epoch, train_accuracy=correct/count, train_samples=count,
                **{key: value/count for key, value in totals.items()},
                validation_clean_accuracy=vc/vn, validation_pgd_accuracy=accuracy,
                best_validation_accuracy=best, next_lr=optimizer.param_groups[0]['lr'])
        payload = {'format': FORMAT, 'state_dict': cpu_state(net), 'classes': train_data.classes,
                   'profile': config['profile'], 'model_settings': cfg['model'], 'objective_settings': cfg['objective_settings'],
                   'run_id': run.id, 'project_commit': run.meta.get('git_commit'),
                   'project_source_sha256': run.meta.get('source_sha256'),
                   'source': source, 'epoch': epoch, 'best_validation_accuracy': best, 'best_epoch': best_epoch,
                   'training_complete': epoch == epochs, 'training_config': config,
                   'data_fingerprint': train_fp, 'validation_fingerprint': val_fp,
                   'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'rng': rng_state()}
        if improved:
            run.checkpoint('best', payload)
        run.checkpoint('last', payload)
    # Earlier selected best is complete once the whole requested training finished.
    best_path = run.path/'checkpoints/best.pt'
    if best_path.is_file():
        saved_best = torch.load(best_path, map_location='cpu', weights_only=True)
        saved_best['training_complete'] = True
        saved_best['training_finished_epoch'] = epochs
        run.checkpoint('best', saved_best)
    elif settings.get('resume'):
        # A resumed run may never improve its inherited best; do not label last as best.
        run.record('best_checkpoint_note', 'No new best in resumed segment; use the previous run best after full-training provenance review')
    run.record('training_result', {'epochs': epochs, 'best_epoch': best_epoch, 'best_validation_accuracy': best,
                                 'selection': 'validation original PGD, fixed validation batch size/order; test not used'})
