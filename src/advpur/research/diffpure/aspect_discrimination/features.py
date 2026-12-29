"""Deterministic feature extraction from the project's normalized gray ResNet-18."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def encode(net, x, all_layers=False):
    m = net.backbone
    h = m.maxpool(m.relu(m.bn1(m.conv1(net.normalize(x)))))
    features = []
    for i, block in enumerate((m.layer1,m.layer2,m.layer3,m.layer4)):
        h = block(h)
        if all_layers or i == 3:
            features.append(m.avgpool(h).flatten(1))
    return features, m.fc(features[-1])


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def margin(logits, y):
    target = logits.gather(1,y[:,None]).squeeze(1)
    other = logits.masked_fill(F.one_hot(y, logits.shape[1]).bool(), -torch.inf).amax(1)
    return target-other


def class_prototypes(trained, labels, classes=10):
    f = unit(trained)
    centroids = []
    for cls in range(classes):
        group = f[labels == cls]
        if not len(group):
            raise ValueError("Missing training class")
        centroids.append(group.mean(0))
    return unit(torch.stack(centroids))
