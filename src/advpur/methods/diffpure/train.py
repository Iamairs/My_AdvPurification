from ...common.training.diffusion import train_diffusion


def train(config, run, device):
    return train_diffusion(config, run, device)
