from ...common.training.diffusion import train_diffusion


def train_prior(config, run, device):
    return train_diffusion(config, run, device)
