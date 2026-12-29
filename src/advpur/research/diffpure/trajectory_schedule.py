"""One first-step reference shared by all denoised-image interventions."""
import torch

from .layer_guidance import refine, steer
from .trajectory_readout import agreement_radius


def weights(plan):
    """Nominal pixel levels per DDIM callback, in reverse execution order."""
    if plan in ("B0", "B1"):
        return [0.] * 20
    if plan in ("B2", "B3", "B4"):
        n = {"B2": 4, "B3": 10, "B4": 20}[plan]
        return [0.] * (20-n) + [6./n] * n
    if plan in ("B5", "B6"):
        return [6.*i/210 for i in range(1, 21)]
    raise ValueError(f"Unknown guidance schedule {plan}")


def relative_margin(target, radius, head):
    """Fraction of the joint margin retained across all three layer predictions."""
    own = agreement_radius(target[:, None], head)
    return (radius / own.clamp_min(1e-8)).clamp(0, 1)


def guided(purifier, net, reference, x, noise, plan):
    """Return edited image, reference and gain. Retain the outer graph if requested."""
    if (purifier.noise_steps, purifier.steps, purifier.sampler) != (180, 20, "ddim"):
        raise ValueError("Expected 180/20 DDIM")
    if purifier.sampling.get("ddim_eta", 0) != 0 or noise.shape != x.shape:
        raise ValueError("Expected deterministic reverse process and paired noise")
    schedule = weights(plan)
    t = torch.full((len(x),), 179, device=x.device, dtype=torch.long)
    initial = purifier.process.q_sample(2*x-1, t, noise=noise)
    target = gain = None
    step = 0

    def intervene(pred):
        nonlocal step, target, gain
        level = schedule[step]
        step += 1
        if step == 1 or level:
            img = ((pred+1)*.5).clamp(0, 1)
        if step == 1:
            target, radius = reference(net, img)
            gain = (relative_margin(target, radius, net.backbone.fc)
                    if plan == "B6" else torch.ones_like(radius))
        if not level:
            return pred
        # Treat the target as fixed in the inner update. A distinct clone keeps
        # the outer derivative through both the state and first-step target.
        update = steer(net, img.clone(), target, gain, level)
        return 2*update-1

    result = ((purifier._reverse(initial, denoised_fn=intervene)+1)*.5).clamp(0, 1)
    if step != 20:
        raise ValueError("Missing predicted-clean events")
    if plan == "B1":
        result = refine(net, result, target, gain)
    return result, target, gain
