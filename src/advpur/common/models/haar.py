"""One-level orthonormal Haar transforms for image or feature tensors."""
import torch


def haar_split(image):
    if image.ndim != 4 or any(size % 2 for size in image.shape[-2:]):
        raise ValueError("Haar expects an NCHW tensor with even spatial dimensions")
    a, b = image[..., ::2, ::2], image[..., ::2, 1::2]
    c, d = image[..., 1::2, ::2], image[..., 1::2, 1::2]
    return ((a + b + c + d) * .5, (a + b - c - d) * .5,
            (a - b + c - d) * .5, (a - b - c + d) * .5)


def haar_merge(low, vertical, horizontal, diagonal):
    a = (low + vertical + horizontal + diagonal) * .5
    b = (low + vertical - horizontal - diagonal) * .5
    c = (low - vertical + horizontal - diagonal) * .5
    d = (low - vertical - horizontal + diagonal) * .5
    top = torch.stack((a, b), dim=-1).flatten(-2)
    bottom = torch.stack((c, d), dim=-1).flatten(-2)
    return torch.stack((top, bottom), dim=-2).flatten(-3, -2)
