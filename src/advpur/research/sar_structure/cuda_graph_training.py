"""Run fixed-batch FP32 native paired training with CUDA graph U-Net calls."""
from pathlib import Path
import torch

from advpur.common.artifacts import file_hash
from advpur.common.models.upstream import guided_package


def prepare_timestep_embedding(shape, device):
    unet, _ = guided_package()
    original = unet.timestep_embedding
    steps = torch.arange(shape['diffusion_steps'], device=device)
    embeddings = original(steps, shape['model_channels'])

    def embed(times, dim, max_period=10000):
        if times.dtype != torch.long or dim != shape['model_channels'] or max_period != 10000:
            return original(times, dim, max_period)
        return embeddings.index_select(0, times)

    unet.timestep_embedding = embed


def capture(model, config, device):
    """The original embedding is precalculated for all supported integer timesteps."""
    shape = config['diffusion']['model']
    settings = config['training']
    if (device.type != 'cuda' or settings['amp'] or shape['rescale_timesteps']
            or shape['dropout']):
        raise ValueError('CUDA graph requires the native fixed-batch FP32 training recipe')
    prepare_timestep_embedding(shape, device)
    sample_args = (
        torch.zeros(settings['batch_size'], shape['in_channels'], shape['image_size'],
                    shape['image_size'], device=device),
        torch.zeros(settings['batch_size'], device=device, dtype=torch.long),
    )
    model.train()
    with torch.random.fork_rng(devices=[device.index]):
        torch.cuda.make_graphed_callables(model, sample_args)
    return model


if __name__ == '__main__':
    from advpur.cli import main
    from advpur.common.training import diffusion

    load = diffusion.load_diffusion

    def load_with_graph(config, device, trainable=False):
        model, process, info = load(config, device, trainable)
        if trainable:
            capture(model, config, device)
            info['cuda_graph'] = {'batch_size': config['training']['batch_size'],
                                  'implementation_sha256': file_hash(Path(__file__))}
        return model, process, info

    diffusion.load_diffusion = load_with_graph
    main(default_task='train_diffusion', expected_method='diffpure')
