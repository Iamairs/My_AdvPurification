"""Spatial conditioning for a frozen semantic encoder and one trainable diffusion decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from . import fidelity, joint, local


MODES = ("continue", "supervise", "low", "high", "mean", "delta")
PERTURB = ("aligned", "off", "mean", "roll")


def condition(low, high, mode, action="aligned"):
    """Never use another sample, a class label or an absolute position map."""
    if mode not in MODES or action not in PERTURB or low.shape != high.shape or low.ndim != 4:
        raise ValueError("Check spatial inputs and registered controls")
    if mode in ("continue", "supervise") or action == "off":
        return None
    grid = low if mode == "low" else high if mode == "high" else high-low
    if mode == "mean" or action == "mean":
        grid = grid.mean((2, 3), keepdim=True).expand_as(grid)
    if action == "roll":
        grid = torch.roll(grid, (grid.shape[-2]//2, grid.shape[-1]//2), dims=(-2, -1))
    return grid


def normalize(grid, groups=16):
    if grid.ndim != 4 or groups <= 0 or grid.shape[1] % groups:
        raise ValueError("Invalid number of spatial channel groups")
    blocks = grid.float().reshape(len(grid), groups, -1)
    return (blocks*torch.rsqrt(blocks.square().mean(2, keepdim=True)+1e-6)).reshape_as(grid)


def expand_grid(grid, weights):
    """Fixed separable bilinear interpolation with a deterministic CUDA backward."""
    with torch.autocast(grid.device.type, enabled=False):
        a = F.linear(grid.float(), weights)
        return F.linear(a.transpose(-1, -2), weights).transpose(-1, -2)


class SpatialCondition(nn.Module):
    """The two fixed 1x1 projections share the target space of one clean teacher layer."""

    def __init__(self, base, low, high, mode):
        super().__init__()
        if mode not in MODES or not base.feedback or (base.low, base.high, base.actual) != (16, 180, 100):
            raise ValueError("Unexpected spatial model")
        self.base = base.eval().requires_grad_(False)
        self.mode = mode
        for key, pair in zip(("low", "high"), (low, high)):
            weight, bias = pair
            if weight.shape != (256, 448, 1, 1) or bias.shape != (256,):
                raise ValueError("Incompatible spatial probe")
            self.register_buffer(key+"_weight", weight.detach().clone())
            self.register_buffer(key+"_bias", bias.detach().clone())
        basis = F.interpolate(torch.eye(8)[None], size=16, mode="linear", align_corners=False)
        self.register_buffer("interp", basis[0].T.contiguous())
        self.project = nn.Sequential(nn.Conv2d(256, 128, 1), nn.SiLU(), nn.Conv2d(128, 448, 1))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    @property
    def backbone(self):
        return self.base.backbone

    def train_decoder(self):
        self.eval().requires_grad_(False)
        self.backbone.output_blocks.train().requires_grad_(True)
        self.backbone.out.train().requires_grad_(True)
        self.project.train().requires_grad_(self.mode not in ("continue", "supervise"))
        return self

    @staticmethod
    def extract(encoded):
        h, _, skips = encoded
        idx = next(i for i in reversed(range(len(skips))) if skips[i].shape[-2:] == (16, 16))
        if h.shape[1:] != (256, 8, 8) or skips[idx].shape[1:] != (192, 16, 16):
            raise ValueError("Incorrect feature stride")
        return torch.cat([F.avg_pool2d(skips[idx], 2), h], dim=1), idx

    def high(self, x, field):
        z = self.base.encode(*self.base.state(x, self.base.high, field, self.base.actual))
        return self.base.vector(z[0]), self.extract(z)[0]

    def observe(self, x, field):
        if field.shape != x.shape or x.ndim != 4 or x.shape[1:] != (1, 128, 128):
            raise ValueError("Check the signed noise field and image size")
        vp, hp = self.high(x, field)
        vn, hn = self.high(x, -field)
        low = self.base.encode(*self.base.state(x, self.base.low))
        xl, idx = self.extract(low)
        with torch.autocast(x.device.type, enabled=False):
            l = F.conv2d(xl.float(), self.low_weight, self.low_bias).relu()
            h = F.conv2d((hp.float()+hn.float())*.5, self.high_weight, self.high_bias).relu()
        return low, idx, (vp+vn)*.5, l, h

    def decode(self, x, context, action):
        (middle, embed, skips), idx, hint, low, high = context
        grid = condition(low, high, self.mode, action)
        if grid is not None:
            move = self.project(normalize(grid))
            middle = middle+move[:, :256].to(middle.dtype)
            skips = list(skips)
            adjust = expand_grid(move[:, 256:], self.interp)
            skips[idx] = skips[idx]+adjust.to(skips[idx].dtype)
        raw = self.base.decode(middle, embed, skips, hint)
        r = self.base.radius
        return (x+r*torch.tanh(raw[:, 1:]-self.base.sigma/r*raw[:, :1])).clamp(0, 1)

    def forward(self, x, field=None, *, action="aligned"):
        if field is None:
            field = torch.randn_like(x)
        return self.decode(x, self.observe(x, field), action)


def representation(reader, z):
    """Run the teacher once per image for both third-stage and pooled outputs."""
    m = reader.backbone
    v = m.maxpool(m.relu(m.bn1(m.conv1(reader.normalize(z)))))
    grid = m.layer3(m.layer2(m.layer1(v)))
    return grid, m.avgpool(m.layer4(grid)).flatten(1)


def objective(model, readers, batch, config, amp):
    x, clean, target, field, t, eps = batch
    n = len(x)
    a = model.base.alpha[t, None, None, None]
    state = a.sqrt()*(2*clean[n:]-1)+(1-a).sqrt()*eps
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        image = model(x, field)
        standard = model.backbone(state, t)[:, :1].float()
    pixel = local.paired_error(image, clean[:n])
    region = fidelity.region_loss(image, clean[:n])
    epsilon = F.mse_loss(standard, eps)
    responses, grids = (x.new_zeros(()) for _ in range(2))
    for k, expected in zip(("current", "other"), target.split(512, dim=1)):
        net = readers[k]
        local_map, vector = representation(net, image)
        fc = net.backbone.fc
        angle = joint.angular_error(vector, expected)
        dist = fidelity.soft_target(fc(vector), fc(expected))
        responses = responses+.5*(config["angle"]*angle+config["distribution"]*dist)
        if config["spatial"]:
            with torch.no_grad():
                clean_map, _ = representation(net, clean[:n])
            grids = grids+.5*joint.angular_error(local_map.flatten(1), clean_map.flatten(1))
    loss = pixel+config["region"]*region+config["epsilon"]*epsilon+responses+config["spatial"]*grids
    terms = (loss, pixel, epsilon, responses, region, grids)
    return loss, torch.stack([v.detach() for v in terms])
