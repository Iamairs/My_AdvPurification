"""Two additional frozen readers. Use stock torchvision modules with CIFAR strides."""

import torch
from torch import nn
import torchvision
from advpur.common.artifacts import file_hash
from advpur.common.config import ROOT

WEIGHTS = ROOT / "checkpoints/shared/classifiers/cifar10/refine"
UPSTREAM = "786c16252c0fc58ee9adac063f8337cc4a7a497a"
FILES = {
    "mobilenetv2": (
        "cifar10_mobilenetv2_x1_0-fe6a5b48.pt",
        "fe6a5b4808c9b1b7a440c02fa19a10dc3d8ea5c63e38381b2f60b1937958735e",
    ),
    "shufflenetv2": (
        "cifar10_shufflenetv2_x1_0-98807be3.pt",
        "98807be3dc892c61e7be9930e1bd2fbf801e58a21e0ec17efc79a24ff5047285",
    ),
}
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def build(name):
    if name == "mobilenetv2":
        net = torchvision.models.mobilenet_v2(weights=None, num_classes=10)
        net.features[0][0].stride = (1, 1)
        net.features[2].conv[1][0].stride = (1, 1)
        net.features[2].stride = 1
    elif name == "shufflenetv2":
        net = torchvision.models.shufflenet_v2_x1_0(weights=None, num_classes=10)
        net.conv1[0].stride = (1, 1)
        net.maxpool = nn.Identity()
    else:
        raise ValueError(name)
    return net


def load(name, device):
    filename, digest = FILES[name]
    path = WEIGHTS / filename
    if file_hash(path) != digest:
        raise ValueError(f"Unexpected {name} weights")
    net = build(name)
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return (
        nn.Sequential(torchvision.transforms.Normalize(MEAN, STD), net)
        .to(device)
        .eval()
        .requires_grad_(False)
    )


def metadata():
    return dict(files=FILES, upstream=UPSTREAM, mean=MEAN, std=STD, torchvision=torchvision.__version__)
