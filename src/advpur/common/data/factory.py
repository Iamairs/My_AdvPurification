"""Dataset contracts shared by all methods. Pixels stay in [0,1], before normalization."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..artifacts import file_hash, json_hash
from ..config import resolve_path
from .mstar import MstarDataset, validate_dataset_config


def source_manifest(dataset):
    return dataset.manifest if hasattr(dataset, 'manifest') else json.loads(dataset.manifest_path.read_text(encoding='utf-8'))


def _balanced(records, classes, limit):
    if limit is None:
        return records
    if int(limit) <= 0:
        raise ValueError('Dataset limit must be positive or null')
    groups = [[r for r in records if r['class'] == c] for c in classes]
    return [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)][:int(limit)]


class ImageDataset(Dataset):
    def finish(self, manifest, records, limit):
        self.manifest = manifest
        self.manifest_sha256 = json_hash(manifest)
        self.dataset_version = manifest['dataset_version']
        self.gray_representation = manifest.get('gray_representation', 'rgb' if self.channels == 3 else 'display_grayscale')
        self.decoder_layout = None
        self.classes = manifest['class_names']
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.full_count = len(records)
        if not records:
            raise ValueError(f'Empty dataset split: {self.split}')
        self.records = _balanced(records, self.classes, limit)
        self.ids_sha256 = json_hash([r['output'] for r in self.records])
        self.content_sha256 = json_hash([{'id': r['output'], 'sha256': r['sha256']} for r in self.records])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        if hasattr(self, 'arrays'):
            image = Image.fromarray(self.arrays[record['index']])
        else:
            with Image.open(self.root / record['output']) as source:
                image = source.copy()
        expected_mode = 'RGB' if self.channels == 3 else 'L'
        if image.mode != expected_mode:
            if not self.convert_mode:
                raise ValueError(f'Image mode differs; explicitly enable dataset.convert_mode: {record["output"]}')
            image = image.convert(expected_mode)
        if image.size != (self.expected_size, self.expected_size):
            if not self.resize:
                raise ValueError(f'Image size differs; explicitly enable dataset.resize: {record["output"]}')
            image = image.resize((self.expected_size, self.expected_size), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32).copy()
        tensor = torch.from_numpy(array.transpose(2, 0, 1) if array.ndim == 3 else array[None]) / 255
        return tensor, self.class_to_idx[record['class']], record['output']


class FolderDataset(ImageDataset):
    """root/{train,val,test}/{class}/image, with one shared, content-based manifest."""
    def __init__(self, settings, split, limit=None):
        self.root = resolve_path(settings['root'])
        self.split, self.channels, self.expected_size = split, int(settings['channels']), int(settings['image_size'])
        self.resize, self.convert_mode = bool(settings.get('resize', False)), bool(settings.get('convert_mode', False))
        directories = settings.get('splits', {'train': 'train', 'val': 'val', 'test': 'test'})
        if set(directories) != {'train', 'val', 'test'}:
            raise ValueError('Image folder must define independent train/val/test directories')
        roots = {s: (self.root / p).resolve() for s, p in directories.items()}
        overlap = any(a != b and (a.is_relative_to(b) or b.is_relative_to(a)) for a in roots.values() for b in roots.values())
        if overlap or len(set(roots.values())) != 3 or any(not p.is_relative_to(self.root) or not p.is_dir() for p in roots.values()):
            raise ValueError('Split directories must be distinct existing directories inside dataset.root')
        classes = settings.get('class_names') or sorted(p.name for p in roots['train'].iterdir() if p.is_dir())
        if not classes or len(set(classes)) != len(classes):
            raise ValueError('Classes must be nonempty and unique')
        records, seen = [], {}
        for part, directory in roots.items():
            actual = {p.name for p in directory.iterdir() if p.is_dir()}
            if actual != set(classes):
                raise ValueError(f'Class folders differ in split {part}')
            for name in classes:
                for path in sorted((directory / name).rglob('*')):
                    if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}:
                        continue
                    if not path.resolve().is_relative_to(self.root):
                        raise ValueError('Image path escaped dataset root')
                    digest = file_hash(path)
                    if settings.get('check_split_duplicates', True) and digest in seen and seen[digest] != part:
                        raise ValueError('Identical image content occurs across dataset splits')
                    seen[digest] = part
                    records.append({'output': path.relative_to(self.root).as_posix(), 'class': name, 'model_split': part, 'sha256': digest})
        manifest = {'dataset_version': settings['version'], 'class_names': list(classes), 'records': records,
                    'preprocessing': {'channels': self.channels, 'image_size': self.expected_size,
                                      'resize': self.resize, 'convert_mode': self.convert_mode}}
        self.finish(manifest, [r for r in records if r['model_split'] == split], limit)


class Cifar10Dataset(ImageDataset):
    def __init__(self, settings, split, limit=None):
        from torchvision.datasets import CIFAR10
        if settings['channels'] != 3 or settings['image_size'] != 32:
            raise ValueError('Native CIFAR-10 requires RGB 32x32')
        self.root = resolve_path(settings['root'])
        self.split, self.channels, self.expected_size = split, 3, 32
        self.resize = self.convert_mode = False
        fraction = float(settings.get('val_fraction', .1))
        split_seed = int(settings.get('split_seed', 20261109))
        if not 0 < fraction < 1:
            raise ValueError('CIFAR val_fraction must be in (0,1); val comes from official training set')
        original = CIFAR10(str(self.root), train=split != 'test', download=bool(settings.get('download', False)))
        self.arrays = original.data
        labels = np.asarray(original.targets)
        classes = list(original.classes)
        if settings.get('class_names') and list(settings['class_names']) != classes:
            raise ValueError('CIFAR class_names must follow the official label order')
        indices = list(range(len(labels)))
        if split != 'test':
            rng, train, val = np.random.default_rng(split_seed), [], []
            for label in range(len(classes)):
                group = rng.permutation(np.flatnonzero(labels == label))
                n = max(1, min(len(group)-1, int(round(len(group)*fraction))))
                if len(group) < 2:
                    raise ValueError('Each CIFAR training class requires at least two samples')
                val.extend(group[:n].tolist()); train.extend(group[n:].tolist())
            indices = sorted(train if split == 'train' else val)
        # Both official train and test files enter every split's dataset identity.
        files = [(name, file_hash(self.root / original.base_folder / name))
                 for name, _ in original.train_list + original.test_list]
        manifest = {'dataset_version': settings['version'], 'class_names': classes, 'source_files': files,
                    'split_policy': {'val_fraction': fraction, 'seed': split_seed, 'algorithm': 'stratified_numpy_pcg64_v1'},
                    'image_size': 32, 'channels': 3, 'gray_representation': 'rgb'}
        records = [{'output': f'{split}/{classes[int(labels[i])]}/{i:06d}.png', 'index': i,
                    'class': classes[int(labels[i])], 'sha256': __import__('hashlib').sha256(self.arrays[i].tobytes()).hexdigest()}
                   for i in indices]
        self.finish(manifest, records, limit)


def make_dataset(config, split, *, full=False):
    if split not in {'train', 'val', 'test'}:
        raise ValueError('Unknown dataset split')
    settings = config['dataset']
    limit = None if full else config.get('limits', {}).get(split)
    backend = settings.get('type', 'mstar')
    if backend == 'mstar':
        dataset = MstarDataset(settings.get('root', config['paths'].get('mstar')), split, limit,
                               expected_size=int(settings.get('image_size', 128)))
    elif backend == 'imagefolder':
        dataset = FolderDataset(settings, split, limit)
    elif backend == 'cifar10':
        dataset = Cifar10Dataset(settings, split, limit)
    else:
        raise ValueError(f'Unsupported dataset backend: {backend}')
    validate_dataset_config(dataset, config)
    return dataset
