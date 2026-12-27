"""Two-input diagnostics. Clean counterfactuals are never fed to a deployed purifier."""
import torch


def sample_classes(y, per_class, seed):
    if y.ndim != 1 or y.numel() == 0 or per_class < 1:
        raise ValueError("Expected a nonempty label vector and a positive quota")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    ids = []
    for label in torch.unique(y.cpu()):
        candidates = torch.where(y.cpu() == label)[0]
        if len(candidates) < per_class:
            raise ValueError("Incomplete class")
        ids.append(candidates[torch.randperm(len(candidates), generator=rng)[:per_class]])
    return torch.cat(ids).sort().values.to(y.device)


def pathway_effects(predictions, delta):
    """Average each path's two marginals. Project before averaging across samples."""
    if set(predictions) != {"cc", "pc", "cp", "pp"}:
        raise ValueError("Need the four input combinations")
    if any(v.shape != delta.shape for v in predictions.values()):
        raise ValueError("Mismatched paired images")
    cc, pc, cp, pp = [predictions[k].double() for k in ("cc", "pc", "cp", "pp")]
    d = delta.double().flatten(1)
    energy = d.square().sum(1)
    if not (energy > 0).all():
        raise ValueError("Projection needs a nonzero perturbation per sample")

    def project(x):
        return (x.flatten(1)*d).sum(1)/energy

    a, b = .5*((pc-cc)+(pp-cp)), .5*((cp-cc)+(pp-pc))
    return dict(start=project(a), observation=project(b), total=project(pp-cc),
                interaction=project(pp-pc-cp+cc),
                energy_ratio=((pp-cc).flatten(1).square().sum(1)/energy).sqrt())
