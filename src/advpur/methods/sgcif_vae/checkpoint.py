from __future__ import annotations

import torch

from ...common.artifacts import file_hash, json_hash
from ...common.config import resolve_path
from .model import OFFICIAL_CLASSES, SGCIFVAE, build_model, output_order
from .source import provenance

FORMAT = 'advpur_sgcif_vae_v1'


def load_system(config, device, classes, dataset_info):
    cfg = config['sgcif_vae']
    if config.get('experiment_mode', 'full_system') != 'full_system':
        raise ValueError('SGCIF-VAE is a jointly trained full system; fixed-classifier module adaptation is not implemented')
    path_value = cfg.get('checkpoint')
    source = provenance()
    if not path_value:
        raise FileNotFoundError('Set sgcif_vae.checkpoint to the trained joint model; evaluation never invents random weights')
    path = resolve_path(path_value)
    sha = file_hash(path)
    if cfg.get('sha256') and sha != cfg['sha256']:
        raise ValueError('SGCIF-VAE checkpoint hash mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if cfg.get('checkpoint_format', 'native') == 'official':
        if not cfg.get('sha256'):
            raise ValueError('Official checkpoints require explicit SHA256 after download/inspection')
        if cfg['model'] != {'d': 128, 'z': 2048}:
            raise ValueError('Official ResNet checkpoint expects d128/z2048')
        state = payload.get('state_dict', payload)
        state = {key.removeprefix('module.'): value for key, value in state.items()}
        source_classes = OFFICIAL_CLASSES
        profile, training_info = 'official', {'origin': 'author released weights; local preprocessing not claimed identical'}
    else:
        if payload.get('format') != FORMAT or payload.get('model_settings') != cfg['model']:
            raise ValueError('Native SGCIF-VAE checkpoint format/model mismatch')
        if payload['source'] != source:
            raise ValueError('SGCIF-VAE source identity differs from training')
        if config['profile'] != 'smoke' and payload['profile'] == 'smoke':
            raise ValueError('Smoke SGCIF-VAE weights cannot enter formal evaluation')
        if config['profile'] != 'smoke' and not payload.get('training_complete', False):
            raise ValueError('Interrupted/incomplete training cannot silently become a formal trained baseline')
        train_data = payload['data_fingerprint']
        for key in ('manifest_sha256', 'dataset_version', 'channels', 'image_size'):
            if train_data[key] != dataset_info[key]:
                raise ValueError('SGCIF-VAE dataset differs: ' + key)
        if payload['objective_settings'] != cfg['objective_settings']:
            raise ValueError('Checkpoint training variant/objective differs; use its matching configuration')
        for key in ('attack', 'lr', 'betas', 'lr_step', 'lr_gamma', 'batch_size', 'epochs'):
            if payload['training_config']['sgcif_training'][key] != config['sgcif_training'][key]:
                raise ValueError('Checkpoint training protocol differs: ' + key)
        state, source_classes, profile = payload['state_dict'], payload['classes'], payload['profile']
        training_info = {'origin': 'native_joint_training', 'epoch': payload['epoch'],
                         'run_id': payload.get('run_id'), 'project_commit': payload.get('project_commit'),
                         'project_source_sha256': payload.get('project_source_sha256'),
                         'objective_settings': payload['objective_settings'],
                         'training_attack': payload['training_config']['sgcif_training']['attack'],
                         'training_config_sha256': json_hash(payload['training_config'])}
    net = build_model(cfg['model'], classes).to(device)
    net.load_state_dict(state, strict=True)
    system = SGCIFVAE(net, output_order(source_classes, classes)).to(device).eval().requires_grad_(False)
    info = {'classifier': {'architecture': 'sgcif_vae_joint_resnet18', 'sha256': sha,
                          'classes': classes, 'profile': profile, 'input_normalization': 'none; original internal xi_bn',
                          'output_order': system.output_order.tolist()},
            'experiment_mode': 'full_system', 'source': source, 'training': training_info,
            'batch_coupled': True, 'purification_nfe': 0,
            'inference': 'eval mu; original batch statistics; no reconstruction clamp',
            'gradient': 'autograd through selected Top-k branches; index switches are discrete'}
    return system, info
