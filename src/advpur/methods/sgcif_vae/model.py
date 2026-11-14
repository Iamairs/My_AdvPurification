from __future__ import annotations

import torch

from ..base import Defence
from .source import modules

OFFICIAL_CLASSES = ['2S1', 'BMP2', 'BRDM_2', 'BTR70', 'BTR_60', 'D7', 'T62', 'T72', 'ZIL131', 'ZSU_23_4']


def canonical(name):
    return name.replace('_', '').replace('-', '').upper()


def output_order(source_classes, target_classes):
    source, target = list(map(canonical, source_classes)), list(map(canonical, target_classes))
    if len(source) != 10 or len(set(source)) != 10 or set(source) != set(target) or len(target) != 10:
        raise ValueError('SGCIF-VAE first stage requires the ten MSTAR SOC classes')
    return [source.index(c) for c in target]


def build_model(settings, classes):
    output_order(classes, OFFICIAL_CLASSES)  # fail before constructing an incompatible head
    return modules().model.SG_VGNN(d=int(settings['d']), z=int(settings['z']),
                                 with_classifier=True, mtype='resnet', task='MSTAR_SOC')


class SGCIFVAE(Defence):
    batch_coupled = True

    def __init__(self, model, order):
        super().__init__()
        self.net = model
        self.register_buffer('output_order', torch.tensor(order, dtype=torch.long), persistent=False)

    def forward(self, x):
        # Preserve the one-pass original full system, raw xi and original BN.
        return self.net(x)[0].index_select(1, self.output_order)

    def purify(self, x):
        return self.net(x)[2]

    def classify(self, xi):
        return self.net.classifier(xi).index_select(1, self.output_order)

    def attack_view(self, gradient='exact'):
        if gradient != 'exact':
            raise ValueError('SGCIF-VAE exposes branchwise autograd only; a surrogate must be implemented and labelled separately')
        return super().attack_view(gradient)
