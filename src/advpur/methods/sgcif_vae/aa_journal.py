"""Per-target AA recovery inside a fixed cohort; tensor/RNG writes are atomic."""
from pathlib import Path

import torch

from ...common.training.state import rng_state, restore_rng


class AAJournal:
    def __init__(self, directory, signature, count):
        self.directory = Path(directory)
        self.signature = signature
        if not signature:
            raise ValueError('AA row journal requires the full evaluation/cohort signature')
        self.directory.mkdir(parents=True, exist_ok=True)
        files = sorted(self.directory.glob('*.pt'))
        if len(files) > count or [p.name for p in files] != [f'{i:05d}.pt' for i in range(len(files))]:
            raise ValueError('AA row journal has a gap or incompatible cohort size')

    def load(self, index, original, label, epsilon):
        path = self.directory/f'{index:05d}.pt'
        if not path.is_file():
            return None
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if (saved.get('format') != 'sgcif_vae_aa_row_v1' or saved['signature'] != self.signature or
                saved['index'] != index or saved['label'] != int(label)):
            raise ValueError('AA row journal protocol/model/cohort identity changed')
        adv = saved['adversarial'].to(original)
        if (adv.shape != original.shape or not torch.isfinite(adv).all() or adv.min() < 0 or adv.max() > 1 or
                (adv-original).abs().max() > float(epsilon)+2e-6):
            raise ValueError('Invalid saved AA target pixels/shape/budget')
        restore_rng(saved['rng'])
        saved['adversarial'] = adv
        return saved

    def save(self, index, adversarial, label, seconds, description):
        path = self.directory/f'{index:05d}.pt'
        temp = path.with_suffix('.tmp')
        torch.save({'format': 'sgcif_vae_aa_row_v1', 'signature': self.signature, 'index': index,
                    'adversarial': adversarial.detach().cpu(), 'label': int(label),
                    'seconds': seconds, 'description': description, 'rng': rng_state()}, temp)
        temp.replace(path)
