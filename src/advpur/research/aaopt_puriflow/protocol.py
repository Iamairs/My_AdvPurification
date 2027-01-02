"""Fixed single-reader protocol for both papers."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import yaml

from ...common.artifacts import file_hash, json_hash
from ...common.config import ROOT, resolve_path
from ..aaopt import network, pairs, sampler as aa
from ..mimicdiffusion import edm, resources as r, experiment as base, sampler as noise
from ..puriflow import sampler as pf, super_resolution as sr, real_x2
from . import optimization

CONFIG = ROOT / "configs/research/aaopt_puriflow/paired.yaml"
DOC = ROOT / "docs/research/aaopt_puriflow"
ROUTES = r.ROUTES


@dataclass(frozen=True)
class Method:
    stage: str
    prep: str = "none"
    mode: str = ""
    short: bool = False


METHODS = {
    "input": Method("image"),
    "diffpure": Method("sde"),
    "mdsr": Method("image", "mdsr"),
    "puriflow": Method("sde", "mdsr"),
    "cubic": Method("image", "bicubic"),
    "cubic_sde": Method("sde", "bicubic"),
    "mdsr_aa": Method("image", "mdsr_aa"),
    "puriflow_aa": Method("sde", "mdsr_aa"),
    "real": Method("image", "real"),
    "real_sde": Method("sde", "real"),
    "diffpure10": Method("sde", short=True),
    "puriflow10": Method("sde", "mdsr", short=True),
    "cubic10": Method("sde", "bicubic", short=True),
    "real10": Method("sde", "real", short=True),
    "iosd": Method("iosd"),
    "puriflow_iosd": Method("iosd", "mdsr"),
    "aaopt": Method("aaopt", mode="public"),
    "aaopt_paper": Method("aaopt", mode="paper"),
    "aaopt_prior": Method("aaopt", mode="prior"),
    "aaopt_zero": Method("aaopt", mode="zero"),
    "aaopt_zero_paper": Method("aaopt", mode="zero_paper"),
}


def settings():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    flat = sum(cfg["groups"].values(), [])
    if len(flat) != len(set(flat)) or set(flat) != set(METHODS):
        raise ValueError("Incomplete method grid")
    if (cfg["seed"] != r.plan()["test"]["seed"] or cfg["batch_sde"] != base.BATCH
            or sr.settings()["sde"]["steps"] != r.plan()["test"]["diffpure"]
            or pairs.plan()["inference"]["reference_batch"] != cfg["batch_opt"]):
        raise ValueError("Not the declared paired comparison")
    return cfg


def root(dataset):
    if dataset not in r.DATASETS:
        raise ValueError(dataset)
    return resolve_path(settings()["output"]) / dataset


def batch(method):
    return settings()["batch_opt" if method.stage in ("iosd", "aaopt") else "batch_sde"]


def record(study):
    original = r.sar.read_json(r.DOC / study.dataset / "cohort.json")
    if any(v != original[k] for k, v in study.audit.items()):
        raise ValueError("Dataset, classifier, images, class balance or order changed")
    return dict(**study.audit, paired_baseline=json_hash(original), seed=settings()["seed"],
                torch=str(torch.__version__), arithmetic="strict_fp32", scope="fixed_inputs_only")


def identity(record, name, route, provenance):
    if route not in ROUTES:
        raise ValueError(route)
    spec = METHODS[name]
    sources = [__file__, r.__file__, base.__file__, noise.__file__]
    if spec.stage == "aaopt":
        sources.extend((aa.__file__, network.__file__, optimization.__file__))
    if spec.prep != "none":
        sources.append(sr.__file__)
    if spec.prep == "real":
        sources.append(real_x2.__file__)
    if spec.stage == "iosd":
        sources.extend((pf.__file__, optimization.__file__))
    return dict(cohort=json_hash(record), method=name, route=route, spec=asdict(spec),
                weights=provenance, batch=batch(spec), source=r.rgb.code(*sources), config=file_hash(CONFIG))


class Pipeline:
    """Load each required component once and keep it frozen, with no clean target in the call."""
    def __init__(self, dataset, device, smoke=False):
        self.dataset, self.device, self.smoke = dataset, device, smoke
        self.nets = {}
        self.hashes = {}
        self.sr_spec, self.aa_spec = sr.settings(), pairs.plan()["inference"]

    def vp(self):
        if "vp" not in self.nets:
            eps, sde, digest = r.prior(self.dataset, self.device)
            self.nets.update(vp=eps, sde=sde)
            self.hashes["vp"] = digest
        return self.nets["vp"]

    def additive(self):
        if "prior" not in self.nets:
            if self.dataset == "cifar10":
                prior, info = edm.load(self.device)
            else:
                prior = optimization.AdditiveVP(self.vp()).to(self.device)
                info = dict(sha256=self.hashes["vp"], adapter="nearest VP in sigma space")
            self.nets["prior"] = prior
            self.hashes["prior"] = info
        return self.nets["prior"]

    def build(self, name):
        spec, info = METHODS[name], {}
        if spec.prep.startswith("mdsr"):
            if "mdsr" not in self.nets:
                self.nets["mdsr"] = sr.load_mdsr(self.device)
            info["sr"] = self.sr_spec["mdsr"]
        if spec.prep == "real":
            if "real" not in self.nets:
                self.nets["real"] = real_x2.load_real(self.device)
            info["sr"] = self.sr_spec["real_x2"]
        if spec.stage == "sde":
            self.vp()
            sde = self.nets["sde"]
            cfg = self.sr_spec["sde"]
            level = cfg["short_steps"] if spec.short else cfg["steps"][self.dataset]
            sde.noise_steps = level
            if sde.nfe != level or sde.rand_t or sde.sampling.get("clip_sde_output", False):
                raise ValueError("Unexpected VP-SDE integration")
            info.update(vp=self.hashes["vp"], level=level, dt=sde.dt, epsilon=sde.epsilon)
        if spec.stage in ("aaopt", "iosd"):
            prior = self.additive()
            info.update(prior=self.hashes["prior"])
            if spec.stage == "iosd":
                info["scoreopt"] = self.sr_spec["iosd"]
                self.nets[name] = pf.ScoreOptO(prior)
            else:
                if spec.mode in ("public", "paper"):
                    if "perturbation" not in self.nets:
                        from ..aaopt.train import load_best
                        net, meta = load_best(self.dataset, self.device, smoke=self.smoke)
                        self.nets["perturbation"], self.hashes["perturbation"] = net, meta
                    info.update(perturbation=self.hashes["perturbation"])
                info["aaopt"] = self.aa_spec
                self.nets[name] = aa.AAOpt(prior, self.nets.get("perturbation"),
                                          aa.Recipe(**self.aa_spec), spec.mode).to(self.device)
        return info

    def prepare(self, x, prep):
        if prep == "none":
            return x
        if prep == "bicubic":
            return sr.resize(x, None)
        if prep not in ("real", "mdsr", "mdsr_aa"):
            raise ValueError(prep)
        return sr.resize(x, self.nets["real" if prep == "real" else "mdsr"],
                         down="bicubic_aa" if prep == "mdsr_aa" else "area")

    def __call__(self, name, x, seed, callback=None):
        spec = METHODS[name]
        y = self.prepare(x, spec.prep)
        if spec.stage == "image":
            return y
        if spec.stage == "sde":
            sde = self.nets["sde"]
            cfg = self.sr_spec["sde"]
            level = cfg["short_steps"] if spec.short else cfg["steps"][self.dataset]
            if sde.noise_steps != level:
                raise ValueError("Call build() for the requested SDE level")
            z = noise.initial(y, noise.generator(y, seed))
            return sde(y, noise=z, brownian_entropy=None if seed is None else 710000 + seed)
        if spec.stage == "iosd":
            return self.nets[name](y, seed=seed)
        return self.nets[name](y, seed=seed, raw=True, callback=callback)
