from ...common.training.diffusion import train_diffusion


def train_prior(config, run, device):
    """SAR-domain prior adaptation, explicitly distinguished from the released ImageNet prior."""
    return train_diffusion(config, run, device)


def finetune_dpm(config, run, device):
    """Paper L_P: reconstruction of the clean counterpart of a training adversary."""
    if not config["diffusion"].get("checkpoint"):
        raise FileNotFoundError("Fine-tuning DPM requires a pretrained diffusion checkpoint")
    return train_diffusion(config, run, device, finetune_dpm=True)
