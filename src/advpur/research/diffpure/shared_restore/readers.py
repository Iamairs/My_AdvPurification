"""Load the immutable grayscale readers in the native SOC order, no input transforms besides normalization."""
from torch import nn
from torchvision import models

from advpur.common.models.classifier import Normalize


def independent(arch, checkpoint):
    if arch == "vit_tiny_patch16_gray_mstar":
        from timm.models.vision_transformer import VisionTransformer
        model = VisionTransformer(img_size=128, patch_size=16, in_chans=1, num_classes=10,
                                  embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, qkv_bias=True)
    elif arch == "torchvision_swin_t_gray_mstar":
        model = models.swin_t(weights=None, num_classes=10)
        model.features[0][0] = nn.Conv2d(1, 96, 4, stride=4)
    elif arch == "torchvision_vgg19_gray_mstar":
        model = models.vgg19(weights=None, num_classes=10, init_weights=False)
        model.features[0] = nn.Conv2d(1, 64, 3, padding=1)
        model.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        model.classifier[0] = nn.Linear(512*4*4, 4096)
    else:
        raise ValueError(f"Unknown independent model {arch}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    norm = Normalize(checkpoint["normalization_mean"], checkpoint["normalization_std"])
    return nn.Sequential(norm, model).eval().requires_grad_(False)
