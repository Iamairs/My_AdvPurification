"""Hold DDIM endpoints fixed when measuring the effect of each frozen readout."""
from __future__ import annotations

import torch
from torch.nn.functional import one_hot

from .chain import Pipeline, ddim


def label_gap(logits, labels):
    if (logits.ndim!=2 or logits.shape[0]!=len(labels) or logits.shape[1]<2
            or not torch.isfinite(logits).all()):
        raise ValueError("Malformed logits")
    correct = logits.gather(1,labels[:,None]).squeeze(1)
    other = logits.masked_fill(one_hot(labels,logits.shape[1]).bool(),-torch.inf).amax(1)
    return correct-other


@torch.no_grad()
def measure(models, x, labels, seed, *, example=None):
    """Use the same five draws as the direct evaluation, including its unused probe."""
    if not models or (example is not None and example not in models):
        raise ValueError("Missing readout")
    pur = next(iter(models.values())).pur
    for model in models.values():
        if (not isinstance(model,Pipeline) or model.training or model.pur is not pur or model.zero
                or any(module.training for module in model.modules())):
            raise ValueError("Expected frozen readouts sharing a single DDIM")
    if example is not None and models[example].adapter is None:
        raise ValueError("Example requires a real image edit")
    torch.manual_seed(seed)
    logits,stats,preview = {},{},{}
    for i in range(5):
        noise,_ = torch.randn_like(x),torch.randn_like(x)
        z = ddim(pur,x,noise)
        for name,model in models.items():
            u = z if model.adapter is None else model.adapter(z)
            v = model.classifier(u)
            if not torch.isfinite(v).all():
                raise ValueError("Invalid readout")
            logits[name] = v if i==0 else logits[name]+v
            if model.adapter is not None:
                edit = ((u-z)*255).flatten(1)
                if (not torch.isfinite(edit).all() or edit.abs().max()>8.0001
                        or u.min()<0 or u.max()>1):
                    raise ValueError("Unexpected image edit")
                norm = edit.square().mean(1).sqrt()
                stats[name] = norm if i==0 else stats[name]+norm
            if i==0 and name==example:
                preview = dict(endpoint=z.cpu(),edited=u.cpu())
    mean = {k:v/5 for k,v in logits.items()}
    return dict(pred={k:v.argmax(1).cpu() for k,v in mean.items()},
                gap={k:label_gap(v,labels).cpu() for k,v in mean.items()},
                rms={k:(v/5).cpu() for k,v in stats.items()},preview=preview)
