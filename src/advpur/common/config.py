from __future__ import annotations

import copy
import os
from pathlib import Path
import re
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]


def resolve_path(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return (path if path.is_absolute() else root / path).resolve()


def merge(base: dict, update: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if key != 'model_kwargs' and isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def set_value(config: dict, expression: str) -> None:
    if "=" not in expression:
        raise ValueError(f"Override must be key=value: {expression}")
    key, text = expression.split("=", 1)
    parts = key.split(".")
    node = config
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set nested override: {key}")
    node[parts[-1]] = yaml.safe_load(text)


def _read(path: Path, stack: tuple[Path, ...] = ()) -> dict:
    if path in stack:
        raise ValueError(f"Config inheritance cycle: {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(content, dict):
        raise ValueError(f"Expected mapping in {path}")
    bases = content.pop("extends", [])
    if isinstance(bases, str):
        bases = [bases]
    result: dict = {}
    for base in bases:
        result = merge(result, _read(resolve_path(base), (*stack, path)))
    return merge(result, content)


def _interpolate(config: dict) -> dict:
    def lookup(key: str) -> Any:
        node: Any = config
        for part in key.split("."):
            node = node[part]
        return node

    pattern = re.compile(r"\$\{([^}]+)\}")

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str):
            match = pattern.fullmatch(value)
            if match:
                return copy.deepcopy(lookup(match.group(1)))
            return pattern.sub(lambda m: str(lookup(m.group(1))), value)
        return value

    for _ in range(20):
        result = walk(config)
        if result == config:
            if "${" in yaml.safe_dump(result):
                raise ValueError("Unresolved/cyclic config interpolation")
            return result
        config = result
    raise ValueError("Config interpolation exceeded 20 passes")


def validate_config(config: dict) -> None:
    dataset, classifier = config.get('dataset', {}), config.get('classifier', {})
    channels = int(dataset.get('channels', 1))
    if dataset.get('type', 'mstar') not in {'mstar', 'cifar10', 'imagefolder'}:
        raise ValueError('dataset.type must be mstar, cifar10 or imagefolder')
    if channels not in {1, 3} or int(dataset.get('image_size', 0)) <= 0:
        raise ValueError('Dataset requires channels=1/3 and a positive image_size')
    if dataset.get('type', 'mstar') == 'mstar' and channels != 1:
        raise ValueError('MSTAR manifest backend is grayscale; use imagefolder for RGB')
    if dataset.get('type') == 'cifar10' and (channels != 3 or int(dataset['image_size']) != 32):
        raise ValueError('Native CIFAR-10 requires channels=3 and image_size=32')
    if config['method'] == 'sar_adp' and channels != 1:
        raise ValueError('SAR-ADP teachers require grayscale SAR data; choose DiffPure/RRPD for RGB')
    if int(classifier.get('in_channels', channels)) != channels:
        raise ValueError('Classifier and dataset channels differ')
    if classifier.get('image_size') and int(classifier['image_size']) != int(dataset['image_size']) and not classifier.get('resize_input', False):
        raise ValueError('Classifier/dataset sizes differ; explicitly configure classifier.resize_input')
    if config['method'] == 'sgcif_vae':
        if channels != 1 or int(dataset['image_size']) != 128 or dataset.get('type', 'mstar') != 'mstar':
            raise ValueError('SGCIF-VAE first stage requires MSTAR grayscale 128x128')
        if config.get('experiment_mode', 'full_system') != 'full_system':
            raise ValueError('SGCIF-VAE requires its original jointly trained full system')
        cfg = config['sgcif_vae']
        optimization=cfg.get('attack_optimization',{})
        if config['profile']!='smoke' and any(optimization.get(k,False) for k in ('encoded_companions','deterministic_vjp')) and not optimization.get('validation_report'):
            raise ValueError('Formal AA cache requires a numerical validation report for this checkpoint/device')
        if cfg.get('checkpoint_format', 'native') not in {'native', 'official'}:
            raise ValueError('SGCIF-VAE checkpoint_format must be native or official')
        if cfg.get('checkpoint_format') == 'official' and config.get('reproduction', {}).get('status') != 'author_checkpoint_alignment_local_data':
            raise ValueError('Author checkpoint evaluation must explicitly be labelled author_checkpoint_alignment_local_data')
        objective = cfg['objective_settings']
        if objective['variant'] not in {'at', 'tr'} or objective['objective'] not in {'released', 'paper_objective'}:
            raise ValueError('SGCIF-VAE requires at/tr and released/paper_objective')
        shape = cfg['model']
        if int(shape['d']) < 8 or int(shape['d']) % 8 or int(shape['z']) < 2:
            raise ValueError('SGCIF-VAE requires d divisible by 8 and z>=2')
        if config['profile'] != 'smoke' and shape != {'d': 128, 'z': 2048}:
            raise ValueError('Reduced SGCIF-VAE architecture is smoke only')
        training = config['sgcif_training']
        if min(int(training['batch_size']), int(training['validation_batch_size'])) < 2:
            raise ValueError('SGCIF-VAE training/HSIC requires batches >=2; evaluation batch1 is supported')
        if int(training['epochs']) < 1 or int(training['attack']['steps']) < 1 or int(training['validation_attack']['steps']) < 1:
            raise ValueError('SGCIF-VAE epochs/attack steps must be positive')
        if config['profile'] != 'smoke' and (int(training['batch_size']) != 64 or int(training['epochs']) != 100):
            raise ValueError('Current formal SGCIF-VAE alignment uses 100 epochs and training batch64')
        if int(config['evaluation']['batch_size']) < 1:
            raise ValueError('Evaluation batch must be positive')
        for case in config.get('attacks', []):
            if case.get('gradient', 'exact') != 'exact' or case.get('target', 'defence') != 'defence':
                raise ValueError('SGCIF-VAE baseline evaluation requires full-chain branchwise autograd')
            algorithm = case.get('algorithm', 'pgd')
            expected = 'individual_fixed_clean_companions' if algorithm == 'autoattack' else 'joint_batch'
            if algorithm not in {'pgd', 'autoattack', 'sgcif_released_pgd'} or case.get('batch_semantics') != expected:
                raise ValueError('SGCIF-VAE attack must explicitly declare batch_semantics=' + expected)
            if algorithm == 'sgcif_released_pgd' and (case.get('norm') != 'linf' or int(case['steps']) < 1):
                raise ValueError('Released SGCIF-VAE PGD alignment requires Linf and positive steps')
    if config["method"] in {"sgid", "dilca"}:
        if dataset.get("type", "mstar") != "mstar" or int(dataset["image_size"]) % 8:
            raise ValueError("Paired SAR restoration requires MSTAR and an image size divisible by 8")
    if config['method'] not in {'shared', 'sgcif_vae', 'sgid', 'dilca'}:
        shape = config.get('diffusion', {}).get('model', {})
        score_config = None
        if config.get('diffusion', {}).get('backend') == 'score_sde':
            if config['method'] != 'diffpure' or config.get('purification', {}).get('sampler') != 'sde':
                raise ValueError('score_sde backend requires DiffPure with sampler=sde')
            settings = config['diffusion']['score_sde']
            source = resolve_path(settings['config'])
            if source.is_file():
                raw = yaml.safe_load(source.read_text(encoding='utf-8'))
                raw = merge(raw, settings.get('overrides', {}))
                score_config = raw
                shape = {'in_channels': raw['data']['num_channels'], 'image_size': raw['data']['image_size']}
        if channels == 3 and int(shape.get('in_channels', 3)) != 3:
            raise ValueError('RGB dataset requires a three-channel diffusion model')
        sampling = config.get('purification', {})
        if sampling.get('sampler') == 'sde':
            sde = sampling.get('sde', {})
            expected_betas = (.1, 20.)
            if score_config is not None:
                if score_config.get('training', {}).get('sde') != 'vpsde':
                    raise ValueError('Original DiffPure score adapter requires a VP-SDE checkpoint/config')
                expected_betas = (float(score_config['model']['beta_min']), float(score_config['model']['beta_max']))
            elif config.get('diffusion', {}).get('backend') != 'score_sde':
                if int(shape.get('diffusion_steps', 1000)) != 1000 or shape.get('noise_schedule', 'linear') != 'linear' or not shape.get('learn_sigma', True):
                    raise ValueError('Original guided VP-SDE requires the matched 1000-step linear learned-variance model')
            if (float(sde.get('beta_min', .1)), float(sde.get('beta_max', 20.))) != expected_betas:
                raise ValueError('SDE beta schedule differs from the selected prior training configuration')
            if int(sampling.get('rounds', 1)) != 1:
                raise ValueError('SDE rounds must be 1; multi-round decisions are not implemented')
            if not sampling.get('resize_to_model', True) and int(shape.get('image_size', dataset['image_size'])) != int(dataset['image_size']):
                raise ValueError('SDE state size is fixed; enable resize_to_model or use matching data')
    for section in ('dataset', 'classifier'):
        name = str(config[section]['name'])
        if not re.fullmatch(r'[\w.-]+', name) or name in {'.', '..'}:
            raise ValueError(f'{section}.name must be a safe directory name')


def version_local_paths(local: dict) -> dict:
    """Interpret unversioned keys from the original v3 installer only as v3 resources."""
    local = copy.deepcopy(local)
    paths = local.get('paths', {})
    for old, new in (('mstar', 'mstar_v3'), ('base_classifier', 'classifier_v3'), ('base_metrics', 'metrics_v3')):
        if old in paths:
            paths.setdefault(new, paths.pop(old))
    return local


def load_config(path: str | Path, overrides: list[str] | None = None, overlays: list[str] | None = None) -> dict:
    source = resolve_path(path)
    config = _read(source)
    for overlay in overlays or []:
        config = merge(config, _read(resolve_path(overlay)))
    local = ROOT / "configs/paths.local.yaml"
    if local.is_file():
        config = merge(config, version_local_paths(_read(local)))
    for expression in overrides or []:
        set_value(config, expression)
    config = _interpolate(config)
    config["config_source"] = str(source)
    config['config_overlays'] = [str(resolve_path(p)) for p in overlays or []]
    if config.get("method") not in {"shared", "diffpure", "rrpd", "sar_adp", "sgcif_vae", "sgid", "dilca"}:
        raise ValueError("Unknown method")
    if config.get("profile") not in {"smoke", "benchmark", "paper"}:
        raise ValueError("profile must be smoke, benchmark or paper")
    if config.get("allow_untrained", False) and config["profile"] != "smoke":
        raise ValueError("Untrained models are only allowed in explicitly marked smoke runs")
    validate_config(config)
    return config
