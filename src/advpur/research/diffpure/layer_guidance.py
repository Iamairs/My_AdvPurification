"""Shallow regression to clean ResNet features and differentiable late DDIM guidance."""
import torch
from torch import nn
from torch.nn import functional as F

from .aspect_discrimination.features import encode, unit
from .aspect_discrimination.templates import crop


def early(net, x):
    m = net.backbone
    a = m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(net.normalize(x))))))
    b = m.layer2(a)
    return torch.cat([F.avg_pool2d(v, v.shape[-1]//4).flatten(1) for v in (a, b)], 1)


class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(192*16), nn.Linear(192*16, 512),
                                    nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512))

    def forward(self, h):
        return self.layers(h)


class References(nn.Module):
    def __init__(self, base, heads, bank, centroids):
        super().__init__()
        self.base = base
        self.heads = nn.ModuleDict(heads)
        self.bank = bank
        self.register_buffer("centroids", centroids)
        w = bank.weight.flatten(0, 1)
        self.register_buffer("distance", torch.cdist(w, w, p=1))

    def template(self, x):
        # A sufficient stability test for the *template label*, around the observed input.
        weight = self.bank.weight
        c, b, d = weight.shape
        scores = crop(x, self.bank.size).double() @ weight.view(c*b, d).T
        values = scores.view(-1, c, b).amax(2)
        winner = scores.argmax(1)
        difference = scores.gather(1, winner[:, None]) - scores
        lower = difference - (8/255)*self.distance[winner]
        same = torch.arange(c*b, device=x.device)[None]//b == winner[:, None]//b
        margin = lower.masked_fill(same, torch.inf).amin(1)
        posterior = (values.float() / .15).softmax(1)
        return posterior @ self.centroids, margin.float(), values

    def forward(self, x, kind):
        if kind in self.heads:
            return self.heads[kind](early(self.base, x)), x.new_ones(len(x))
        if kind == "self":
            return encode(self.base, x)[0][-1], x.new_ones(len(x))
        if kind not in ("template", "gated"):
            raise ValueError(kind)
        target, bound, _ = self.template(x)
        # Piecewise differentiable gate, no class labels or query metadata.
        gain = (bound/.25).clamp(0, 1) if kind == "gated" else torch.ones_like(bound)
        return target, gain


def steer(base, z, target, gain, strength):
    """Match the cross-layer estimate, retaining both branches for outer derivatives."""
    outer = torch.is_grad_enabled()
    with torch.enable_grad():
        state = z if z.requires_grad else z.detach().requires_grad_()
        deep = encode(base, state)[0][-1]
        loss = (unit(deep) - unit(target)).square().sum()
        gradient = torch.autograd.grad(loss, state, create_graph=outer)[0]
        scale = (gradient.square().mean((1,2,3), keepdim=True)+1e-14).sqrt()
        shift = -(strength/255)*gain[:, None, None, None]*torch.tanh(gradient/scale)
        result = (state+shift).clamp(0, 1)
    return result if outer else result.detach()


def refine(base, z, target, gain, steps=4, strength=1.5):
    for _ in range(steps):
        z = steer(base, z, target, gain, strength)
    return z


class Guided(nn.Module):
    """Same DDIM draws as the archived baseline, with optional late guidance."""
    def __init__(self, pur, references, kind, inside=False):
        super().__init__()
        self.pur, self.refs, self.kind, self.inside = pur, references, kind, inside

    def forward(self, x):
        from .aspect_discrimination.chain import ddim
        noise = torch.randn_like(x)
        torch.randn_like(x)  # Match the archived probe draw.
        target, gain = self.refs(x, self.kind)
        if self.inside:
            if (self.pur.noise_steps, self.pur.steps, self.pur.sampler) != (180,20,"ddim"):
                raise ValueError("Unexpected sampler")
            t = torch.full((len(x),), 179, device=x.device, dtype=torch.long)
            state = self.pur.process.q_sample(2*x-1, t, noise=noise)
            ticks = iter(range(self.pur.steps, 0, -1))

            def guide(pred):
                if next(ticks) > 4:
                    return pred
                value = ((1+pred)/2).clamp(0, 1)
                return 2*steer(self.refs.base, value, target, gain, 1.5)-1
            z = ((1+self.pur._reverse(state, denoised_fn=guide))/2).clamp(0, 1)
            if next(ticks, None) is not None:
                raise ValueError("Incomplete reverse path")
        else:
            z = refine(self.refs.base, ddim(self.pur, x, noise), target, gain)
        return self.refs.base(z)
