from ...common.training.diffusion import train_diffusion


def train(config, run, device):
    objective = None
    if config.get("asc_training") is not None:
        from .asc_supervision import ASCObjective

        objective = ASCObjective(config).to(device)
    return train_diffusion(config, run, device, objective=objective)
