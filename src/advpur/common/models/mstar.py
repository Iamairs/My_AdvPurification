"""Backbones for the single-channel, 128-pixel MSTAR checkpoints.

The data package supplies an independent reference implementation. Return only
the feature network and head here. The caller owns input normalization.
"""
from torch import nn
from torchvision.models.vgg import cfgs, make_layers

ARCHITECTURES = frozenset({
    "mobilenet_v1_gray_mstar", "torchvision_vgg19_gray_mstar", "vit_tiny_patch16_gray_mstar",
})


def _mobilenet_v1(classes: int) -> nn.Module:
    layers = [nn.Conv2d(1, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True)]
    channels = 32
    for width, count in ((64, 1), (128, 2), (256, 2), (512, 6), (1024, 2)):
        for i in range(count):
            stride = 2 if i == 0 and width != 64 else 1
            layers.extend((
                nn.Conv2d(channels, channels, 3, stride, 1, groups=channels),
                nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                nn.Conv2d(channels, width, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            ))
            channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, classes))


class _GrayVGG19(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.features = make_layers(cfgs["E"])
        self.features[0] = nn.Conv2d(1, 64, 3, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Linear(8192, 4096), nn.ReLU(inplace=True), nn.Dropout(),
            nn.Linear(4096, 4096), nn.ReLU(inplace=True), nn.Dropout(), nn.Linear(4096, classes),
        )

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)).flatten(1))


def build_backbone(name: str, classes: int, image_size: int):
    if image_size != 128 or name not in ARCHITECTURES:
        raise ValueError(f"Unsupported MSTAR backbone or chip size: {name} / {image_size}")
    if name == "mobilenet_v1_gray_mstar":
        return _mobilenet_v1(classes)
    if name == "torchvision_vgg19_gray_mstar":
        return _GrayVGG19(classes)
    import timm

    return timm.create_model("vit_tiny_patch16_224", pretrained=False, img_size=image_size,
                             in_chans=1, num_classes=classes)
