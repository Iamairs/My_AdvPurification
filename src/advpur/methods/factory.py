from __future__ import annotations

from torch import nn
from ..common.artifacts import json_hash

from ..common.models.classifier import classifier_identity, base_classifier_path, load_classifier
from ..common.models.diffusion import DiffusionPurifier, load_diffusion
from ..common.models.paired_restoration import METHODS, load_restorer
from .base import ClassifierDefence
from .diffpure.system import DiffPure
from .rrpd.experts import ExpertEnsemble
from .rrpd.system import RRPD
from .sar_adp.system import SARADP


def make_purifier(config, device, trainable=False, dataset_info=None):
    if config["method"] in METHODS:
        return load_restorer(config, device, dataset_info, trainable=trainable)
    sampling = config["purification"]
    frequency = sampling.get("frequency_projection")
    if frequency is not None and (config["method"] != "diffpure"
                                  or config["diffusion"].get("backend") == "score_sde"
                                  or sampling.get("sampler") not in {"ddpm", "ddim"}
                                  or sampling.get("response_correction") or trainable):
        raise ValueError("Frequency projection is for native discrete DiffPure evaluation without response correction")
    if config["diffusion"].get("backend") == "score_sde":
        if config["method"] != "diffpure" or config["purification"]["sampler"] != "sde" or trainable:
            raise ValueError("Original pretrained score-sde backend is for DiffPure SDE evaluation")
        from .diffpure.score_model import load_score_model
        from .diffpure.sde import SDEPurifier
        model,info,shape,utils,library = load_score_model(config,device)
        purifier = SDEPurifier(model,shape,config["purification"],utils,library)
        info.update(sampler="original_diffpure_vpsde", gradient=config["purification"].get("sde", {}).get("gradient", "adjoint"))
        return purifier,info
    model, process, info = load_diffusion(config, device, trainable=trainable)
    if config["purification"].get("sampler") == "sde":
        if config["method"] != "diffpure":
            raise ValueError("Original SDE backend is a DiffPure branch")
        from .diffpure.sde import SDEPurifier
        purifier = SDEPurifier(model, config["diffusion"]["model"], config["purification"])
        info.update(sampler="original_diffpure_vpsde", gradient=config["purification"].get("sde", {}).get("gradient", "adjoint"),
                    nfe_definition="nominal Euler intervals; excludes solver checks and adjoint backward")
        return purifier, info
    if frequency is not None:
        from ..research.sar_structure.frequency import FrequencyPurifier

        info["frequency_projection"] = frequency
        return FrequencyPurifier(model, process, config["diffusion"]["model"], sampling), info
    return DiffusionPurifier(model, process, config["diffusion"]["model"], sampling), info


def make_system(config, device, classes, dataset_info=None):
    dataset_info = dataset_info or {"manifest_sha256": config.get("resources", {}).get("manifest_sha256"),
                                   "dataset_version": config.get("dataset", {}).get("version")}
    if config['method'] == 'sgcif_vae':
        from .sgcif_vae.checkpoint import load_system
        return load_system(config, device, classes, dataset_info)
    mode = config.get("experiment_mode", "full_system")
    if mode not in {"full_system", "purification_module"}:
        raise ValueError("experiment_mode must be full_system or purification_module")
    classifier_path = base_classifier_path(config) if mode == "purification_module" else config["classifier"]["checkpoint"]
    settings = config.get('base_classifier', config['classifier']) if mode == 'purification_module' else config['classifier']
    classifier, classifier_info = load_classifier(classifier_path, device, classes, expected_data=dataset_info, settings=settings)
    if config["profile"] != "smoke" and classifier_info["profile"] == "smoke":
        raise ValueError("Smoke classifier cannot enter benchmark/paper evaluation")
    info = {"classifier": classifier_info, "experiment_mode": mode}
    if config["method"] == "shared":
        return ClassifierDefence(nn.Identity(), classifier).eval(), info
    purifier, diffusion_info = make_purifier(config, device, dataset_info=dataset_info)
    info["diffusion"] = diffusion_info
    if mode == "purification_module" or config["method"] in METHODS:
        system = ClassifierDefence(purifier, classifier).eval().requires_grad_(False)
        info["purification_nfe"] = purifier.nfe
        return system, info
    if config["method"] == "rrpd":
        settings = config["rrpd"]
        experts = []
        records = []
        for role in settings["roles"]:
            path = settings["experts"].get(role)
            if not path:
                raise FileNotFoundError(f"RRPD expert {role} requires its own checkpoint")
            expert_settings = dict(config.get('base_classifier', config['classifier']))
            expert_settings.pop('sha256', None)
            expert_settings.update(settings.get('expert_settings', {}).get(role, {}))
            expert, record = load_classifier(path, device, classes, expected_data=dataset_info, settings=expert_settings)
            if config["profile"] != "smoke" and record["profile"] == "smoke":
                raise ValueError("Smoke expert cannot enter benchmark/paper evaluation")
            experts.append(expert)
            records.append({"role": role, **record})
        if config["profile"] != "smoke" and len({r["sha256"] for r in records}) != len(records):
            raise ValueError("Distinct RRPD experts cannot silently reuse the same checkpoint")
        classifier = ExpertEnsemble(experts, settings["random_weights"], settings["fusion"], settings["scale"], settings.get("per_sample_weights", False))
        info["experts"] = records
        info["base_classifier_reference"] = classifier_info
        info["classifier"] = {"architecture": "rrpd_ensemble", "sha256": json_hash({"experts": [classifier_identity(r) for r in records], "fusion": {k: settings.get(k) for k in ("random_weights", "fusion", "scale", "per_sample_weights")}}),
                              "classes": classes, "profile": config["profile"]}
        system = RRPD(purifier, classifier)
    elif config["method"] == "sar_adp":
        if config["profile"] != "smoke" and classifier_info["profile"] == "smoke":
            raise ValueError("Smoke classifier cannot enter benchmark/paper evaluation")
        if config["profile"] != "smoke" and not config.get("sar_adp", {}).get("module_ablation", False):
            import torch
            from ..common.config import resolve_path
            payload = torch.load(resolve_path(config["classifier"]["checkpoint"]), map_location="cpu", weights_only=True)
            if payload.get("training_role") != "sar_adp_augmented":
                raise ValueError("Full SAR-ADP requires its augmented classifier; select module_ablation explicitly otherwise")
            if diffusion_info.get("source_method") != "sar_adp":
                raise ValueError("Full SAR-ADP requires a prior trained on its reference images")
        system = SARADP(purifier, classifier)
    else:
        system = DiffPure(purifier, classifier)
    system.eval().requires_grad_(False)
    info["purification_nfe"] = purifier.nfe
    return system, info
