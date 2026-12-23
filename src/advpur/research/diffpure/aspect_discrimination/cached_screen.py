"""Share *only* identical seeded DDIM endpoints during inference-only screening.

The training and gradient-based evaluation paths always call the original chain.
An instance is short-lived and bound to one purifier and one device.
"""
from __future__ import annotations

import hashlib
import torch

from .chain import Pipeline,ddim
from .reference import ReferenceChain
from .templates import BoundedFusion


def readout(model,x,z,purifier):
    if isinstance(model,BoundedFusion):
        logits = readout(model.chain,x,z,purifier)
        return model.templates(x)+model.amplitude*logits.double().softmax(dim=1)
    if model.pur is not purifier:
        raise ValueError("Screening endpoints cannot be shared across purifiers")
    if isinstance(model,ReferenceChain):
        return model.model(model.restorer(x,z))
    if isinstance(model,Pipeline) and not model.zero:
        return model.classifier(z if model.adapter is None else model.adapter(z))
    raise ValueError("Unsupported screening chain")


class EndpointScreen:
    def __init__(self,purifier,device):
        self.purifier = purifier
        self.device = torch.device(device)
        self.cache = {}
        self.hits = 0

    def predict(self,model,cpu_batch,x,seed):
        if torch.is_grad_enabled() or model.training or getattr(self.purifier,"training",False):
            raise RuntimeError("Endpoint reuse is limited to no-grad evaluation")
        if (cpu_batch.device.type!="cpu" or x.device!=self.device or x.dtype!=torch.float32
                or x.shape!=cpu_batch.shape or not torch.equal(cpu_batch,x.cpu())):
            raise ValueError("Device or chip identity mismatch")
        content = hashlib.sha256(cpu_batch.contiguous().numpy().tobytes()).hexdigest()
        key = (seed,tuple(x.shape),content)
        if key not in self.cache:
            torch.manual_seed(seed)
            endpoints = []
            for _ in range(5):
                # Match Pipeline and ReferenceChain, including the unused probe.
                noise,_ = torch.randn_like(x),torch.randn_like(x)
                endpoints.append(ddim(self.purifier,x,noise).cpu())
            self.cache[key] = endpoints
        else:
            self.hits += 1
        total = None
        for endpoint in self.cache[key]:
            v = readout(model,x,endpoint.to(self.device),self.purifier)
            if not torch.isfinite(v).all():
                raise ValueError("Invalid cached evaluation")
            total = v if total is None else total+v
        return (total/5).cpu()
