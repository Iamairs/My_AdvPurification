"""A matched pair of image-only reverse paths through a single frozen DDIM."""
import torch
from torch import nn


def trace(pur, image, noise):
    if image.shape!=noise.shape or pur.steps!=20 or pur.sampler!="ddim" or pur.sampling["ddim_eta"]!=0:
        raise ValueError("Expected paired DDIM-20")
    t = torch.full((len(image),),pur.noise_steps-1,device=image.device,dtype=torch.long)
    initial = pur.process.q_sample(2*image-1,t,noise=noise)
    first = []
    def tap(x):
        if not first:
            first.append(((x+1)*.5).clamp(0,1))
        return x
    y = pur._reverse(initial,denoised_fn=tap)
    return first[0], ((y+1)*.5).clamp(0,1)


def rms(x):
    return x.square().mean((1,2,3),keepdim=True).clamp_min(1.e-16).sqrt()


def step(x, direction, size=3.):
    return (x+direction/rms(direction)*(size/255)).clamp(0,1)


def response(plus, minus, noise, sigma):
    """Secant response of the DDIM endpoint in input-intensity coordinates."""
    odd = (plus-minus)*.5
    axes = (1,2,3)
    num = (odd*noise).mean(axes,keepdim=True)
    den = sigma*noise.square().mean(axes,keepdim=True)
    return (num/den.clamp_min(1.e-12)).clamp(0.,.5)


def local_stats(x, width):
    import torch.nn.functional as F
    radius = width//2
    if width<3 or width%2!=1 or radius>=min(x.shape[-2:]):
        raise ValueError("Need an odd local window")
    def smooth(a):
        return F.avg_pool2d(F.pad(a,(radius,)*4,mode="reflect"),width,1)
    mu = smooth(x)
    return mu, (smooth(x.square())-mu.square()).clamp_min(0.)


def transfer(core, plus, minus, width=7):
    """Keep local brightness of the core. Restore the pair's mean within-window variance."""
    center, energy = local_stats(core,width)
    target = .5*(local_stats(plus,width)[1]+local_stats(minus,width)[1])
    ratio = (target.clamp_min(1.e-6)/energy.clamp_min(1.e-6)).sqrt()
    return (center+ratio*(core-center)).clamp(0,1)


def combine(a, plus, minus, noise, sigma, width=7):
    gain = response(plus,minus,noise,sigma)
    middle = .5*(plus+minus)
    core = a+(middle-a)/(1.-gain)
    return transfer(core,plus,minus,width)


class PairedDDIM(nn.Module):
    """Image in [0,1] -> image in [0,1]. No classification or targets in forward."""
    def __init__(self, purifier, width=7):
        super().__init__()
        self.purifier = purifier
        alpha = float(purifier.process.alphas_cumprod[purifier.noise_steps-1])
        self.sigma = .5*((1-alpha)/alpha)**.5
        self.width = width

    def forward(self, image, noise=None):
        z = torch.randn_like(image) if noise is None else noise
        _, plus = trace(self.purifier,image,z)
        _, minus = trace(self.purifier,image,-z)
        return combine(image,plus,minus,z,self.sigma,self.width)
