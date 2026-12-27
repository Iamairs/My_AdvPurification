"""Sampling and clean calibration. Generation does not accept a query label."""
from __future__ import annotations

import time

import torch

import experiment as ex
from experiment import s, path, semantic, BATCH, DEVICE, TEMP, DOC
from advpur.methods.diffpure.sde import SDEPurifier

TAPS = (0, 4, 9, 14, 19)
QUANTILES = {"zero": 0., "q50": .5, "q90": .9}


class Generator:
    def __init__(self, shared, group, level, digest, sampler="ddim", *, single=False):
        self.shared, self.group, self.level, self.digest = shared, group, level, digest
        self.schedule = path.Schedule(shared.purifier.process, level)
        self.sampler = sampler
        self.paired = not single and sampler == "ddim"
        self.tag = ex.key(group, level)+("_single" if single else "")+("_sde" if sampler == "sde" else "")
        pur = shared.purifier
        self.runner = ex.make_runner(pur.model, BATCH*(2 if self.paired else 1))
        if sampler == "sde":
            if level != 120 or group not in ex.HISTORICAL:
                raise ValueError("Only archived 120-level weights may be used for VP-SDE control")
            self.sde = SDEPurifier(pur.model, pur.model_config,
                                    dict(noise_steps=120, rounds=1, resize_to_model=False,
                                         clip_sde_output=True, sde=dict(dt=.001, gradient="direct"))).eval()
        elif sampler != "ddim":
            raise ValueError("Unknown sampling scheme")

    def info(self, pack, split, route, kind):
        return dict(tag=self.tag, sampler=self.sampler, paired=self.paired, weights=self.digest,
                    grid=self.schedule.grid if self.sampler == "ddim" else dict(level=120, dt=.001, clip=True),
                    batch=BATCH, split=split, route=route, kind=kind, source=pack["parent"],
                    n=len(pack["ids"]), ids=s.json_hash(pack["ids"]), mask_source="evaluation_only",
                    x=s.ct.fingerprint([pack["views"][route]]), field=s.ct.fingerprint([pack["field"]]),
                    torch=str(torch.__version__), code=s.signatures(__file__, path.__file__, semantic.__file__,
                                      ex.__file__, ex.graph_step.__file__, ex.replay.__file__, s.diffusion.__file__))

    def run(self, x, field, split, start, *, adjust=None):
        if self.sampler == "sde":
            if adjust is not None or split != "dev":
                raise ValueError("SDE is a development-only baseline")
            out = self.sde(x, noise=field, brownian_entropy=28176+start)
            return {"image": out}
        result, calibration = {}, []

        def observe(k, state, mean):
            if split == "cal":
                calibration.append(self.shared.classifier(mean))
            if split == "dev" and adjust is None and k in TAPS:
                result[f"estimate{k}"] = mean
                result[f"positive{k}"] = state[:len(x)]

        z = path.reverse(self.runner, self.schedule, x, field, paired=self.paired, adjust=adjust,
                         record=observe)
        if split == "cal":
            result["scores"] = torch.stack(calibration, 1)
        if start == 0:
            with torch.no_grad():
                ordinary = path.reverse(self.shared.purifier.noise_model, self.schedule, x, field,
                                        paired=self.paired, adjust=adjust)
                torch.testing.assert_close(z, ordinary, rtol=0, atol=0)
        result["image"] = z
        return result

    @torch.no_grad()
    def generate(self, pack, split, route, *, late=None, smoke=False):
        kind = "plain" if late is None else "late_"+late["name"]
        cfg = self.info(pack, split, route, kind)
        if late is not None:
            cfg.update(condition=s.ct.fingerprint([late["v"], late["tau"]]), strength=late["strength"])
        folder = self.tag+"/"+split+"/"+route
        cache = TEMP/"generated"/folder/kind
        dest = DOC/"generated"/folder/(kind+".json")
        tag = s.json_hash(cfg)
        hashes, parts = [], {}
        start = time.monotonic()
        for j in range(0, len(pack["ids"]), BATCH):
            file, key = cache/f"{j:04d}.pt", [tag, j]
            sl = slice(j, j+BATCH)
            if smoke or not s.valid(file, key):
                field, x = pack["field"][sl].to(DEVICE), pack["views"][route][sl].to(DEVICE)
                adjust = None if late is None else semantic.late(
                    self.shared.classifier, late["v"][sl].to(DEVICE), late["tau"].to(DEVICE), late["strength"])
                saved = self.run(x, field, split, j, adjust=adjust)
                if (not torch.isfinite(saved["image"]).all() or saved["image"].min() < 0
                        or saved["image"].max() > 1):
                    raise ValueError("Invalid generated image")
                saved = {k: v.cpu().contiguous().clone() for k, v in saved.items()}
                if not smoke:
                    s.save(file, saved, key)
            if not smoke:
                saved = s.load(file, key)
                hashes.append(s.read(file.with_suffix(".json"))["sha256"])
            for name, value in saved.items():
                parts.setdefault(name, []).append(value)
            if j % 500 == 0 or j+BATCH >= cfg["n"]:
                print("generate", self.tag, split, route, kind, min(j+BATCH, cfg["n"]),
                      round(time.monotonic()-start, 1), "s", s.gpu_memory(DEVICE), "MiB", flush=True)
        result = {k: torch.cat(v) for k, v in parts.items()}
        if len(result["image"]) != cfg["n"]:
            raise ValueError("Incomplete sampler output")
        if not smoke:
            s.paths.write_once(dest, dict(**cfg, sha256=hashes, output=s.ct.fingerprint([result["image"]])))
        return result


@torch.no_grad()
def calibration(generator, pack, vectors, *, smoke=False):
    data = generator.generate(pack, "cal", "clean", smoke=smoke)
    ptr = generator.shared.classifier.backbone.fc
    reference = ptr(vectors.to(DEVICE)).cpu()
    tables = {name: semantic.calibrate(data["scores"], reference, q) for name, q in QUANTILES.items()}
    if not smoke:
        meta = generator.info(pack, "cal", "clean", "plain")
        error = semantic.difference(data["scores"], reference).abs()
        s.paths.write_once(DOC/"calibration"/(generator.tag+".json"),
                           dict(protocol=s.json_hash(meta), ids=pack["ids"], quantiles=QUANTILES,
                                reference=s.ct.fingerprint([vectors]), n=len(reference),
                                thresholds={k: v.tolist() for k, v in tables.items()},
                                outside={k: (error > v).any(-1).float().mean(0).tolist() for k, v in tables.items()}))
    return tables
