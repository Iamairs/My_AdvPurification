"""Training-only scattering-center supervision for native MSTAR DiffPure."""

from __future__ import annotations

from collections import defaultdict
import math
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from ...common.artifacts import file_hash
from ...common.data import PairedDataset


LABEL_FORMAT = "advpur_mstar_asc_heatmaps_v1"


def _paired(original, path, profile, role):
    if not path:
        raise ValueError(f"asc_training requires a paired {role} manifest")
    paired = PairedDataset(original, path)
    if paired.manifest.get("role") != role:
        raise ValueError(f"Expected a {role} manifest: {paired.root}")
    if profile != "smoke" and paired.manifest.get("profile") != "benchmark":
        raise ValueError(f"Expected benchmark {role} data for formal training")
    if any(record.get("split") not in {"train", "val"}
           or not record.get("sha256") or not sid.startswith(record["split"] + "/")
           for sid, record in paired.records.items()):
        raise ValueError(f"Expected hashed train/val records only: {paired.root}")
    return paired


class ASCTrainingDataset(Dataset):
    def __init__(self, original, settings, profile, seed):
        self.original = original
        pair_path = settings.get("adversarial_pairs")
        self.pairs = _paired(original, pair_path, profile, "adversarial") if pair_path else None
        self.labels = None
        self.label_indices = list(range(len(original)))
        self.epsilon = float(settings["epsilon"])
        if not math.isfinite(self.epsilon) or not 0 < self.epsilon <= 1:
            raise ValueError("asc_training.epsilon must be in (0,1]")
        if self.pairs is not None:
            attack = self.pairs.manifest.get("recipe", {}).get("attack", {})
            if attack.get("norm") != "linf" or not math.isclose(float(attack.get("epsilon", -1)), self.epsilon):
                raise ValueError("Adversarial manifest must match the configured L-infinity budget")
        mode = settings["label_mode"]
        if mode != "none":
            self.labels = _paired(original, settings.get("labels"), profile, "clean_asc")
            if self.labels.manifest.get("format") != LABEL_FORMAT:
                raise ValueError("Unsupported ASC heatmap format")
            for record in original.records:
                label = self.labels.records[record["output"]]
                if label.get("source_sha256") != record["source_sha256"]:
                    raise ValueError(f"ASC label references a different raw chip: {record['output']}")
        if mode == "shuffled":
            groups = defaultdict(list)
            for index, record in enumerate(original.records):
                groups[record["class"]].append(index)
            rng = random.Random(seed)
            for indices in groups.values():
                if len(indices) < 2:
                    raise ValueError("Shuffled ASC needs at least two images per class per split")
                rng.shuffle(indices)
                for image, other in zip(indices, indices[1:] + indices[:1]):
                    self.label_indices[image] = other

    def fingerprint(self):
        sources = {"adversarial_pairs": self.pairs, "labels": self.labels}
        return {
            name: {"path": str(source.root), "manifest_sha256": file_hash(source.root / "manifest.json"),
                   "recipe": source.manifest.get("recipe")}
            for name, source in sources.items() if source is not None
        }

    def __len__(self):
        return len(self.original)

    def __getitem__(self, index):
        if self.pairs is None:
            clean, _, _ = self.original[index]
            observed = clean
        else:
            clean, observed, _, sid = self.pairs[index]
            if (observed - clean).abs().amax() > self.epsilon + 1e-6:
                raise ValueError(f"Saved adversarial input exceeds the configured budget: {sid}")
        if self.labels is None:
            return clean, observed
        _, heatmap, _, label_id = self.labels[self.label_indices[index]]
        if not torch.any(heatmap > 0):
            raise ValueError(f"Empty ASC heatmap: {label_id}")
        return clean, observed, heatmap


def paired_noise(process, clean, adversarial, noise, times):
    """q(clean, effective_noise) equals q(adversarial, noise)."""
    ratios = torch.as_tensor(process.sqrt_alphas_cumprod / process.sqrt_one_minus_alphas_cumprod,
                             dtype=clean.dtype, device=clean.device)
    scale = ratios[times].view(-1, 1, 1, 1)
    return noise + scale * (adversarial - clean)


def heatmap_loss(logits, target):
    """Give the sparse center pixels and the rest of the image equal weight."""
    target = target.flatten(1)
    logits = logits.float().flatten(1)
    positive = -(target * F.logsigmoid(logits)).sum(1) / target.sum(1).clamp_min(1)
    background = 1 - target
    negative = -(background * F.logsigmoid(-logits)).sum(1) / background.sum(1).clamp_min(1)
    return (positive + negative) * 0.5


class ASCObjective(nn.Module):
    config_section = "asc_training"

    def __init__(self, config):
        super().__init__()
        self.settings = config[self.config_section]
        model = config["diffusion"]["model"]
        if config["dataset"]["name"] != "mstar_soc" or (model["in_channels"], model["image_size"]) != (1, 128):
            raise ValueError("ASC training requires native 128x128 grayscale MSTAR")
        self.paired_trajectory = self.settings.get("paired_trajectory", "direct")
        if self.paired_trajectory not in {"direct", "adbm_bridge"}:
            raise ValueError("Choose direct or adbm_bridge for the paired training trajectory")
        if self.paired_trajectory == "adbm_bridge":
            if not self.settings.get("adversarial_pairs"):
                raise ValueError("ADBM bridge requires a separate train/val paired manifest")
            if not config["diffusion"].get("checkpoint") and not config["training"].get("resume"):
                raise ValueError("ADBM bridge requires a native diffusion initialization or a matching resume checkpoint")
        if (config["purification"].get("sampler") not in {"sde", "ddim", "ddpm"}
                or config["purification"].get("resize_to_model")):
            raise ValueError("ASC training requires native diffusion without resizing")
        mode = self.settings["label_mode"]
        self.weight = float(self.settings["weight"])
        self.max_steps = int(self.settings["max_noise_steps"])
        if (mode not in {"matched", "shuffled", "none"} or not math.isfinite(self.weight) or
                self.weight < 0 or (mode == "none") != (self.weight == 0)):
            raise ValueError("Use positive ASC weight with matched/shuffled labels, or zero with label_mode=none")
        if self.max_steps != int(config["purification"]["noise_steps"]):
            raise ValueError("ASC max_noise_steps must equal purification.noise_steps")
        self.structure_loss = self.settings.get("structure_loss", "heatmap")
        if self.structure_loss not in {"heatmap", "contrast"}:
            raise ValueError("ASC structure loss must be heatmap or contrast")
        self.head = None if mode == "none" or self.structure_loss == "contrast" else nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )

    def datasets(self, config, train, val, run):
        def wrap(dataset, seed):
            if config["profile"] != "smoke" and len(dataset) != dataset.full_count:
                raise ValueError("Use profile=smoke for limited ASC training datasets")
            return ASCTrainingDataset(dataset, self.settings, config["profile"], seed)

        seed = int(config["seed"])
        train, val = wrap(train, seed), wrap(val, seed + 1)
        run.record("training_objective", {"name": "mstar_asc", "settings": self.settings,
                                          "input_source": "saved_train_val_pairs" if train.pairs is not None else "clean",
                                          "train": train.fingerprint(), "val": val.fingerprint()})
        return train, val

    def forward(self, model, process, batch, device, *, include_aux=True):
        if process.model_mean_type.name != "EPSILON" or not 0 < self.max_steps <= process.num_timesteps:
            raise ValueError("ASC requires epsilon prediction and a valid diffusion timestep range")
        clean, observed = (image.to(device) * 2 - 1 for image in batch[:2])
        times = torch.randint(self.max_steps, (len(clean),), device=device)
        noise = torch.randn_like(clean)
        if self.paired_trajectory == "adbm_bridge":
            from ...research.sar_structure.bridge import bridge_noise

            noise = bridge_noise(process, clean, observed, noise, times, self.max_steps - 1)
        elif self.settings.get("adversarial_pairs"):
            noise = paired_noise(process, clean, observed, noise, times)
        if self.weight == 0 or not include_aux:
            base = process.training_losses(model, clean, times, noise=noise)["loss"]
            return base, {"diffusion_loss": base}

        restored = None

        def predict(noisy, steps, **kwargs):
            nonlocal restored
            output = model(noisy, steps, **kwargs)
            restored = process._predict_xstart_from_eps(noisy, times, output[:, :clean.shape[1]].float())
            return output

        base = process.training_losses(predict, clean, times, noise=noise)["loss"]
        heatmap = batch[2].to(device)
        if self.structure_loss == "contrast":
            from ...research.sar_structure.response import scatter_contrast_loss

            with torch.autocast(device_type=device.type, enabled=False):
                auxiliary = scatter_contrast_loss((restored.float() + 1) / 2, (clean + 1) / 2, heatmap)
        else:
            auxiliary = heatmap_loss(self.head(restored), heatmap)
        return base + self.weight * auxiliary, {"diffusion_loss": base, "asc_loss": auxiliary}
