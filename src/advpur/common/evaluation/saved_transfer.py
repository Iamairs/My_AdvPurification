"""Reuse classifier transfer attacks with explicit source and pixel identity checks."""
from __future__ import annotations

import json
from collections import OrderedDict

import torch
import yaml

from ..artifacts import file_hash, json_hash
from ..config import resolve_path
from ..models.classifier import classifier_identity


class SavedTransferInputs:
    def __init__(self, path, data, fingerprint, cases, classifier_info):
        self.path = resolve_path(path)
        meta_path = self.path / 'metadata.json'
        config_path = self.path / 'config.resolved.yaml'
        meta = json.loads(meta_path.read_text(encoding='utf-8-sig'))
        config = yaml.safe_load(config_path.read_text(encoding='utf-8-sig'))
        if meta['status'] != 'completed' or meta['artifacts']['data'] != fingerprint:
            raise ValueError('Saved transfer source must be completed with identical dataset identity')
        source_classifier = meta['artifacts'].get('blind_attack_classifier')
        if source_classifier is None or classifier_identity(source_classifier) != classifier_identity(classifier_info):
            raise ValueError('Saved transfer source used a different attack classifier')
        source_cases = {case['name']: case for case in config['attacks']}
        if not cases or any(case.get('target') != 'classifier' or source_cases.get(case['name']) != case for case in cases):
            raise ValueError('Only identical classifier transfer attack protocols can be reused')
        expected_ids = [record['output'] for record in data.records]
        if len(set(expected_ids)) != len(expected_ids):
            raise ValueError('Dataset has duplicate sample IDs')
        self.fingerprint = fingerprint
        self.cases = {case['name']: case for case in cases}
        self.locations, self.hashes = {}, {}
        self.cache = OrderedDict()
        for name, case in self.cases.items():
            locations, found = {}, []
            for index, shard in enumerate(sorted((self.path / 'adversarial' / name).glob('*.pt'))):
                if shard.name != f'{index:07d}.pt':
                    raise ValueError('Saved attack shard gap')
                self.hashes[str(shard.relative_to(self.path))] = file_hash(shard)
                saved = torch.load(shard, map_location='cpu', weights_only=True)
                if saved['threat'] != case or saved['data_fingerprint'] != fingerprint:
                    raise ValueError('Saved attack protocol/data fingerprint differs')
                ids, images, labels = saved['sample_ids'], saved['images'], saved['labels']
                if len(ids) != len(images) or len(ids) != len(labels):
                    raise ValueError('Saved attack shard lengths differ')
                if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
                    raise ValueError('Saved attack pixels outside [0,1] or non-finite')
                for i, sid in enumerate(ids):
                    if sid in locations:
                        raise ValueError('Duplicate saved attack sample')
                    locations[sid] = (shard, i)
                found.extend(ids)
            if found != expected_ids:
                raise ValueError('Saved attacks do not cover the exact evaluation manifest in order')
            self.locations[name] = locations
        self.provenance = {
            'path': str(self.path), 'run_id': meta['run_id'], 'sample_count': len(data),
            'metadata_sha256': file_hash(meta_path), 'config_sha256': file_hash(config_path),
            'attack_files': self.hashes, 'attack_files_sha256': json_hash(self.hashes),
            'attack_classifier': classifier_identity(source_classifier),
            'scope': 'Identical saved classifier transfer attacks; no adaptive attack against this defence.',
        }

    def batch(self, name, images, labels, ids):
        values, saved_labels = [], []
        for sid in ids:
            shard, index = self.locations[name][sid]
            if shard not in self.cache:
                key = str(shard.relative_to(self.path))
                if file_hash(shard) != self.hashes[key]:
                    raise ValueError('Saved attack shard changed since source validation')
                self.cache[shard] = torch.load(shard, map_location='cpu', weights_only=True)
                if len(self.cache) > 4:
                    self.cache.popitem(last=False)
            record = self.cache[shard]
            values.append(record['images'][index])
            saved_labels.append(int(record['labels'][index]))
        adversarial = torch.stack(values).to(images)
        if adversarial.shape != images.shape or saved_labels != labels.cpu().tolist():
            raise ValueError('Saved attack shape/labels differ from original data')
        delta = (adversarial - images).flatten(1)
        case = self.cases[name]
        norm = delta.abs().amax(1) if case['norm'] == 'linf' else delta.norm(dim=1) if case['norm'] == 'l2' else None
        if norm is None or (norm > float(case['epsilon']) + 2e-6).any():
            raise ValueError('Saved attack violated perturbation budget')
        return adversarial
