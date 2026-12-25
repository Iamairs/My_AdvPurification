"""Full-field image fidelity proxies in the displayed amplitude domain."""
import torch
from torch.nn import functional as F


def structural_similarity(x, y):
    """Mean of the 11x11 Gaussian-window SSIM map on valid pixels, L=1."""
    t = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    w = torch.softmax(-.5*(t/1.5).square(), dim=0)
    moments = torch.cat((x, y, x*x, y*y, x*y))
    a, b, aa, bb, ab = F.conv2d(moments, torch.outer(w, w)[None, None]).chunk(5)
    v = (aa-a*a).clamp_min(0)+(bb-b*b).clamp_min(0)
    contrast = (2*(ab-a*b)+.03**2)/(v+.03**2)
    luminance = (2*a*b+.01**2)/(a*a+b*b+.01**2)
    return (contrast*luminance).flatten(1).mean(1)


def edges(x):
    sx = x.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
    return F.conv2d(x, torch.stack((sx, sx.T))[:, None]).flatten(1)


def bright(x):
    """Top one percent by intensity, with inclusive ties at the cut."""
    a = x.flatten(1)
    return a >= a.topk(round(.01*a.shape[-1]), dim=1).values[:, -1:]


def measures(image, clean):
    if image.shape != clean.shape:
        raise ValueError("Unpaired image")
    p, q = bright(image), bright(clean)
    return dict(rmse=(image-clean).flatten(1).square().mean(1).sqrt()*255,
                ssim=structural_similarity(image, clean),
                bright_iou=(p & q).sum(1)/(p | q).sum(1),
                edge_cos=F.cosine_similarity(edges(image), edges(clean)))
