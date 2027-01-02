"""Only pre-existing, fixed classifier inputs. Keep data, reader and prior identities together."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import yaml

from ...common.artifacts import file_hash, json_hash
from ...common.config import ROOT, resolve_path
from ...common.models.classifier import load_classifier
from ...common.models.diffusion import load_diffusion
from ...methods.diffpure import score_model, sde
from ..diffpure.cifar10_readout import protocol as rgb
from ..diffpure.cifar10_readout.levels import evaluate, fit
from ..diffpure.mstar_linear import resources as sar, sampled

DOC = ROOT / "docs/research/mimicdiffusion"
CONFIG = ROOT / "configs/research/mimicdiffusion/study.yaml"
ROUTES = ("clean", *rgb.PRIMARY)
DATASETS = ("mstar", "cifar10")
MSTAR_SHA = "eaafeb3c2bb941c6362e62e799adc25bb3b2bc6a725ae164d70022573a066199"
digest = sar.tensor_digest


def plan():
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if (settings["mstar"] != sar.CONFIG or settings["cifar10"] != fit.CONFIG
            or settings["official"]["steps"] != 100 or settings["test"]["per_class"] != 20):
        raise ValueError("Unexpected experiment inputs")
    return settings


def configuration(dataset):
    if dataset not in DATASETS:
        raise ValueError(dataset)
    return sar.configuration() if dataset == "mstar" else fit.config()


def prior(dataset, device):
    """Return the same frozen epsilon predictor for the public algorithm and native DiffPure."""
    cfg = configuration(dataset)
    level = plan()["test"]["diffpure"][dataset]
    settings = dict(cfg["purification"], noise_steps=level, sampling_steps=level, clip_sde_output=False)
    if dataset == "mstar":
        report = sar.read_json(DOC.parent / "diffpure/mstar_linear/results/training.json")
        stage = report["stages"]["native"]
        if (report["manifest"] != sar.MANIFEST or stage["sha256"] != MSTAR_SHA
                or report["native"]["best"]["step"] != 197000):
            raise ValueError("Wrong native prior")
        cfg["diffusion"].update(checkpoint=stage["path"], use_ema=True)
        net, process, info = load_diffusion(cfg, device)
        if (info["sha256"] != MSTAR_SHA or digest(net.state_dict().values()) != stage["ema"]
                or process.num_timesteps != 1000 or cfg["diffusion"]["model"]["noise_schedule"] != "linear"):
            raise ValueError("Wrong MSTAR EMA or schedule")
        native = sde.SDEPurifier(net, cfg["diffusion"]["model"], settings)
    else:
        net, info, layout, utils, lib = score_model.load_score_model(cfg, device)
        if (info["sha256"] != cfg["cifar_readout"]["score_sha256"] or not info["ema_loaded"]
                or info["score_model_config"]["model"]["scale_by_sigma"]
                or layout != {"image_size": 32, "in_channels": 3}):
            raise ValueError("Wrong VP prior")
        native = sde.SDEPurifier(net, layout, settings, utils, lib)
    if net.training or any(p.requires_grad for p in net.parameters()) or native.nfe != level:
        raise ValueError("Prior must be frozen with the declared DiffPure level")
    return net, native.eval(), info["sha256"]


@dataclass
class Study:
    dataset: str
    images: dict
    labels: torch.Tensor
    ids: list
    reader: torch.nn.Module
    audit: dict

    @property
    def shape(self):
        return tuple(self.images["clean"].shape[1:])


@torch.no_grad()
def load(dataset, device):
    cfg = configuration(dataset)
    if dataset == "mstar":
        samples, archive = sampled.cohort(cfg)
        fp, settings = samples.fingerprint, cfg["classifier"]
        reader, info = load_classifier(settings["checkpoint"], device, fp["classes"],
                                       expected_data=fp, settings=settings)
        images, expected, records = {"clean": samples.clean}, {}, {}
        for key in ROUTES[1:]:
            images[key], expected[key], records[key] = sampled.fetch(archive, samples, "resnet18", sar.READER, key)
        manifest = sar.MANIFEST
    else:
        samples = rgb.samples(cfg, "test")
        reader, info = rgb.classifier(cfg, samples, device)
        images, records = evaluate.fixed_inputs(cfg, reader, samples, device)
        manifest = cfg["resources"]["manifest_sha256"]
        expected = {k: torch.tensor(list(map(int, v["original"]))) for k, v in records.items()}
    labels = samples.labels
    if (info["sha256"] != cfg["resources"]["classifier_sha256"] or reader.training
            or any(p.requires_grad for p in reader.parameters()) or tuple(images) != ROUTES
            or not torch.equal(labels, torch.arange(10).repeat(20)) or len(set(samples.ids)) != 200):
        raise ValueError("Mismatch in class balance, fixed reader, IDs or attack order")
    sources = {}
    for key, batch in images.items():
        delta = float((batch - samples.clean).abs().max())
        if (batch.shape != samples.clean.shape or batch.dtype != torch.float32
                or not torch.isfinite(batch).all() or batch.min() < 0 or batch.max() > 1 or delta > 8/255 + 2e-6):
            raise ValueError("Invalid images or perturbation budget")
        logits = torch.cat([reader(x.to(device)).cpu() for x in batch.split(16)])
        pred = logits.argmax(1)
        gaps = []
        if key in expected:
            for j in torch.where(pred != expected[key])[0].tolist():
                old = int(expected[key][j])
                gap = float(logits[j].max() - logits[j, old])
                # This one archived near tie is also an error in FP64. Do not drop the image.
                if ((dataset, key, samples.ids[j], old, int(pred[j]), int(labels[j])) !=
                        ("mstar", "fgsm_8_255", "test/ZSU234/HB15045.png", 3, 7, 9) or gap > .003):
                    raise ValueError("Unexpected source prediction mismatch on " + key)
                gaps.append(dict(id=samples.ids[j], archived=old, current=int(pred[j]), gap=gap))
        sources[key] = dict(sha256=digest([batch]), max_linf=delta, correct=int((pred == labels).sum()),
                            predictions=pred.tolist(), cache=records.get(key), archive_differences=gaps)
    audit = dict(dataset=dataset, manifest=manifest, classifier=cfg["classifier"]["name"], sha256=info["sha256"],
                 classes=samples.fingerprint["classes"], ids=samples.ids, labels=labels.tolist(),
                 order_sha256=json_hash(samples.ids), shape=list(samples.clean.shape), inputs=sources)
    return Study(dataset, images, labels, samples.ids, reader, audit)
