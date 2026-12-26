"""Paired first-stage controls for pretraining, semantic supervision and feedback."""
import torch
from torch.nn import functional as F

from . import fidelity, local


# Each run uses the same class-distribution and feature targets on the output image.
# The vector loss is on the internal descriptor, distinct from those image losses.
def settings(name):
    if name not in ("image", "read", "low", "both", "early", "scratch", "plain", "noscore", "color"):
        raise ValueError("Unknown isolation experiment")
    source = "none" if name in ("image", "read") else ("early" if name == "early" else "self")
    return dict(source=source, vector=0. if name == "image" else .25, high=name in ("both", "early"),
                pretrained=name not in ("scratch", "plain"), epsilon=0. if name in ("plain", "noscore") else .5,
                region=.5, angle=.4, distribution=.1, attenuated=.15, fraction=.8, temperature=2.,
                recipe="color" if name == "color" else "mixed")


def objective(model, readers, batch, config, amp):
    x, clean, target, field, t, eps = batch
    n = len(x)
    features = dict(current=target[:, :512], other=target[:, 512:])
    zero = x.new_zeros(())
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        high = model.observe(x, field) if config["high"] else None
        image, low = model.estimate(x, high, source=config["source"])
        if config["epsilon"]:
            alpha = model.alpha[t, None, None, None]
            state = alpha.sqrt()*(2*clean[n:]-1)+(1-alpha).sqrt()*eps
            score = model.backbone(state, t)[:, :1].float()
    epsilon = F.mse_loss(score, eps) if config["epsilon"] else zero
    vector = zero
    if config["vector"]:
        vector = F.mse_loss(low, features["current"])
        if high is not None:
            vector = .5*(F.mse_loss(high, features["current"])+vector)
        vector = vector/model.scale.square()
    pixel = local.paired_error(image, clean[:n])
    region = fidelity.region_loss(image, clean[:n])
    response = fidelity.compare(readers, image, features, angular=config["angle"],
                                distribution=config["distribution"])
    partial = x+config["fraction"]*(image-x)
    response = response+fidelity.compare(readers, partial, features, angular=0., distribution=config["attenuated"])
    loss = pixel+config["region"]*region+config["epsilon"]*epsilon+config["vector"]*vector+response
    return loss, torch.stack([x.detach() for x in (loss, pixel, epsilon, vector, response, region)])
