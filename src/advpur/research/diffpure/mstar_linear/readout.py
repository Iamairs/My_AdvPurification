"""Clean-only regression and full-chain restoration with one shared U-Net."""
from __future__ import annotations

import torch

from ....common.artifacts import atomic_json, file_hash
from ....common.models.diffusion import DiffusionPurifier
from .. import trajectory_reference as tr
from ..reference_mechanism import ablation, conditioned, embedding, regression
from ..shared_restore.shared import SharedRestore
from .resources import READER, read_json, save_tensor, tensor_digest


class LinearRestore(SharedRestore):
    """The 100/180 reference is fixed. The DDIM starting level belongs to the trained path."""

    def generate(self, x, noise):
        pur = self.purifier
        if pur.noise_steps == 180:
            return super().generate(x, noise)
        if (pur.noise_steps not in (20, 120) or pur.steps != 20 or pur.sampler != "ddim"
                or pur.sampling["ddim_eta"] != 0 or noise.shape != x.shape):
            raise ValueError("Expected the matched direct75 DDIM-20 chain")
        t = torch.full((len(x),), pur.noise_steps-1, device=x.device, dtype=torch.long)
        state = pur.process.q_sample(2*x-1, t, noise=noise)
        return ((pur._reverse(state)+1)*.5).clamp(0, 1)


def sampler(model, process, cfg, level):
    settings = dict(sampler="ddim", noise_steps=level, sampling_steps=20, ddim_eta=0.,
                    rounds=1, gradient_checkpointing=True, resize_to_model=False, gray_output="first")
    return DiffusionPurifier(model, process, cfg["diffusion"]["model"], settings).eval().requires_grad_(False)


def fields(images, seed, batch, device):
    result = []
    for start in range(0, len(images), batch):
        rng = torch.Generator(device=device).manual_seed(seed+start)
        result.append(torch.randn(images[start:start+batch].shape, generator=rng, device=device).cpu())
    return torch.cat(result)


@torch.no_grad()
def descriptors(purifier, reader, clean, settings, device):
    field = fields(clean, settings["noise_seed"], settings["noise_batch"], device)
    observed, targets = [], []
    batch = settings["feature_batch"]
    for x, z in zip(clean.split(batch), field.split(batch), strict=True):
        x = x.to(device)
        estimate = ablation.estimate(purifier.process, purifier.noise_model, x, z.to(device),
                                     settings["actual"], settings["condition"])
        observed.append(regression.flat(tr.responses(reader, estimate)[0], "4").cpu())
        targets.append(tr.responses(reader, x)[1].cpu())
    return torch.cat(observed), torch.cat(targets), tensor_digest([field])


class DescriptorReadout(conditioned.OrdinaryReadout):
    """Architecture-specific observations are already reduced to one descriptor per chip."""

    def forward(self, stats):
        return self.head(self.encoder((stats-self.mean)/self.scale))*self.output_scale+self.output_center


def regress(obs, targets, settings, *, descriptor_dims=None):
    width, output = descriptor_dims or (1024, 512)
    if (obs.shape != (len(targets), width) or targets.shape != (len(obs), output)
            or not obs.isfinite().all() or not targets.isfinite().all()):
        raise ValueError("Invalid deep features")
    mu = obs.mean(0)
    sd = obs.std(0, unbiased=False).clamp_min(1e-5)
    center = targets.mean(0)
    scale = (targets-center).square().mean().sqrt()
    if not scale > 0:
        raise ValueError("Degenerate training features")
    x, y = (obs-mu)/sd, (targets-center)/scale
    torch.manual_seed(settings["seed"])
    net = embedding.Regression(width, output)
    rng = torch.Generator().manual_seed(settings["seed"]+100)
    opt = torch.optim.AdamW(net.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, settings["epochs"], eta_min=settings["eta_min"])
    trace = []
    for epoch in range(1, settings["epochs"]+1):
        total = 0.
        for ids in torch.randperm(len(x), generator=rng).split(settings["batch"]):
            loss = net.loss(x[ids], x[ids], y[ids], "mlp")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite feature regression")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach())*len(ids)
        trace.append(dict(epoch=epoch, loss=total/len(x), lr=schedule.get_last_lr()[0]))
        schedule.step()
    factory = DescriptorReadout if descriptor_dims else conditioned.OrdinaryReadout
    reader = factory(net.encoder, net.head, mu, sd, center, scale)
    return reader.eval().requires_grad_(False), trace


def load_readout(folder, identity, device):
    checkpoint = folder/"reader.pt"
    record = read_json(folder/"reader.json")
    if record["identity"] != identity or record["sha256"] != file_hash(checkpoint):
        raise ValueError("Readout and shared diffusion checkpoint do not match")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (state["identity"] != identity or state["trace"] != record["trace"]
            or state["trace"][-1]["epoch"] != identity["settings"]["epochs"]
            or not all(w.isfinite().all() for w in state["reader"].values())):
        raise ValueError("Invalid or incomplete readout")
    dims = identity.get("descriptor_dims")
    width, output = dims or (1024, 512)
    network = embedding.Regression(width, output)
    factory = DescriptorReadout if dims else conditioned.OrdinaryReadout
    reader = factory(network.encoder, network.head, torch.zeros(width), torch.ones(width),
                     torch.zeros(output), torch.ones(()))
    reader.load_state_dict(state["reader"], strict=True)
    return reader.eval().requires_grad_(False).to(device)


def reader_identity(cfg, train_fingerprint, checkpoint):
    return dict(profile=cfg["profile"], train=train_fingerprint, classifier=READER, diffusion=file_hash(checkpoint),
                settings=cfg["linear_retraining"]["readout"], torch=str(torch.__version__),
                code=[file_hash(m) for m in (__file__, tr.__file__, ablation.__file__, conditioned.__file__,
                                             embedding.__file__, regression.__file__)])


def fit(cfg, purifier, classifier, clean, checkpoint, folder, device):
    if clean.fingerprint["split"] != "train":
        raise ValueError("Only the clean train split may fit a readout")
    if any(p.requires_grad for model in (classifier, purifier) for p in model.parameters()):
        raise ValueError("Freeze the U-Net and the classifier before fitting the readout")
    identity = reader_identity(cfg, clean.fingerprint, checkpoint)
    if not (folder/"reader.json").exists():
        obs, targets, field = descriptors(purifier, classifier, clean.clean, identity["settings"], device)
        reader, trace = regress(obs, targets, identity["settings"])
        digest = save_tensor(folder/"reader.pt", dict(identity=identity, reader=reader.state_dict(), trace=trace))
        atomic_json(folder/"reader.json", dict(identity=identity, trace=trace, sha256=digest, field=field,
                                               observations=tensor_digest([obs]), targets=tensor_digest([targets])))
        print("fitted", folder.name, "reader", trace[-1], flush=True)
    return load_readout(folder, identity, device)
