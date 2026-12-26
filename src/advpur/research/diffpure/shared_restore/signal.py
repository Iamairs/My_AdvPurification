"""Training objectives that tie a restored image to the clean response of the same sample."""
import torch
from torch.nn import functional as F

from . import joint, local


def response(reader, image):
    """The ten-class head is not needed. Keep the original grayscale preprocessing."""
    m = reader.backbone
    v = m.maxpool(m.relu(m.bn1(m.conv1(reader.normalize(image)))))
    for layer in (m.layer1, m.layer2, m.layer3, m.layer4):
        v = layer(v)
    return m.avgpool(v).flatten(1)


def paired_response(teachers, x, target, weights):
    """Same-instance directional agreement, optionally measured with a second training teacher."""
    total = x.new_zeros(())
    for name, strength in weights.items():
        if strength:
            current = response(teachers[name], x)
            total = total+strength*joint.angular_error(current, target[name])
    return total


def objective(model, readers, batch, config, amp):
    x, clean, features, field, t, eps = batch
    n = len(x)
    a = model.alpha[t, None, None, None]
    state = a.sqrt()*(2*clean[n:]-1)+(1-a).sqrt()*eps
    target = dict(current=features[:, :512], other=features[:, 512:])
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        high = model.observe(x, field)
        source = config["source"]
        image, low = model.estimate(x, high, source=source)
        standard = model.backbone(state, t)[:, :1].float()
    pixel = local.paired_error(image, clean[:n])
    epsilon = F.mse_loss(standard, eps)
    vector = .5*(F.mse_loss(high, target["current"])+F.mse_loss(low, target["current"]))/model.scale.square()
    alignment = paired_response(readers, image, target, config["responses"])
    loss = pixel+config["epsilon"]*epsilon+config["vector"]*vector+alignment
    values = (loss, pixel, epsilon, vector, alignment)
    return loss, torch.stack([v.detach() for v in values])
