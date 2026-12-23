"""Attenuate a proposed image update when two reference classes nearly tie."""
import torch


def shrink_edit(scores, endpoint, proposed):
    prob = torch.softmax(scores.float() / .075, dim=1)
    first, second = prob.topk(2, dim=1).values.unbind(1)
    weight = (first - second).square()
    return torch.lerp(endpoint, proposed, weight[:, None, None, None]), weight
