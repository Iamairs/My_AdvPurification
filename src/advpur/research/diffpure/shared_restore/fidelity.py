"""Training-only controls for useful structure and uncertainty in bounded single-pass restoration."""
import torch
from torch.nn import functional as F

from . import local, signal


def area_weights(clean):
    """Continuous, position-free weights for strong returns and nearby low returns.

    Training targets use grayscale magnitude only. No raw phase, annotations or
    test-time masks are required. Unit mean weights keep the scale predictable.
    """
    def mean(x, size):
        return F.avg_pool2d(x, size, stride=1, padding=size//2, count_include_pad=False)

    def normalize(x):
        return x/(x.mean((2, 3), keepdim=True)+1e-8)

    local_power = mean(clean.square(), 3)
    strong = normalize(local_power.square())
    # Expand continuously with a 25-pixel window to cover low-amplitude neighbors.
    background = normalize(mean(strong, 25)/(mean(clean, 5).square()+.04))
    return .5*strong+.5*background


def region_loss(output, clean):
    """Additional pixel and local-contrast terms, independent of teacher predictions."""
    weights = area_weights(clean)
    error = (output-clean)*(255/8)
    def smooth(k):
        return F.avg_pool2d(error, k, stride=1, padding=k//2, count_include_pad=False)
    detail = smooth(5)-smooth(17)
    return (weights*(error.square()+detail.square())).mean()


def soft_target(current, target, temp=2.):
    """Temperature-scaled teacher distribution. Never read a class ID."""
    clean = F.log_softmax(target/temp, dim=1)
    restored = F.log_softmax(current/temp, dim=1)
    return (clean.exp()*(clean-restored)).sum(1).mean()


def compare(teachers, image, target, *, angular, distribution):
    value = image.new_zeros(())
    for k in ("current", "other"):
        reader = teachers[k]
        current = signal.response(reader, image)
        if angular:
            value = value+angular*.5*signal.joint.angular_error(current, target[k])
        if distribution:
            value = value+distribution*.5*soft_target(reader.backbone.fc(current), reader.backbone.fc(target[k]))
    return value


def objective(model, readers, batch, config, amp):
    x, clean, target, field, t, eps = batch
    n = len(x)
    a = model.alpha[t, None, None, None]
    state = a.sqrt()*(2*clean[n:]-1)+(1-a).sqrt()*eps
    features = dict(current=target[:, :512], other=target[:, 512:])
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        high = model.observe(x, field)
        image, low = model.estimate(x, high, source=config["source"])
        standard = model.backbone(state, t)[:, :1].float()
    pixel = local.paired_error(image, clean[:n])
    region = region_loss(image, clean[:n])
    epsilon = F.mse_loss(standard, eps)
    vector = (.5*(F.mse_loss(high, features["current"])+F.mse_loss(low, features["current"]))
              /model.scale.square())
    # One intact and optionally a weakened restoration. Weakening moves toward
    # the observed input, never beyond the original corruption or toward a label.
    target_response = compare(readers, image, features, angular=config["angle"],
                              distribution=config["distribution"])
    if config["attenuated"]:
        partial = x+.80*(image-x)
        target_response = target_response+compare(readers, partial, features, angular=0.,
                                                  distribution=config["attenuated"])
    loss = pixel+config["region"]*region+.5*epsilon+.25*vector+target_response
    terms = (loss, pixel, epsilon, vector, target_response, region)
    return loss, torch.stack([value.detach() for value in terms])
