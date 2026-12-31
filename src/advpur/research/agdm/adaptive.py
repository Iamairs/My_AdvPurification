"""Adaptive evaluation of the entire stochastic DDPM defense, with fresh evaluation draws."""
from __future__ import annotations

from dataclasses import asdict
import gc
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ...common.artifacts import atomic_json, file_hash, json_hash
from ...common.attacks import pgd
from ...common.evaluation.arithmetic import arithmetic_identity
from . import fixed, guidance, metrics, protocol, reference, sampling
from .resources import auxiliary, development, folder, res


class Draws:
    """Disjoint stream per batch. Each call recomputes all observations and all reverse steps."""
    def __init__(self, sampler, reader, policy, temperature, seed):
        self.sampler = sampler
        self.reader = reader
        self.policy = policy
        self.temperature = temperature
        self.seed = seed
        self.count = 0
        self.advance = sampler.kernel(policy)

    def image(self, x):
        seed = self.seed+self.count
        self.count += 1
        return self.sampler.run(x, self.policy, seed, temperature=self.temperature, kernel=self.advance)

    def __call__(self, x):
        return self.reader(self.image(x))


class _CheckpointUNet(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, t):
        if torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(self.net, x, t, use_reentrant=False, preserve_rng_state=False)
        return self.net(x, t)


class SDEDraws:
    """Differentiate the actual Euler steps. Only the deterministic U-Net is recomputed."""
    def __init__(self, cfg, net, reader, seed):
        self.sde = sampling.diffpure(cfg, _CheckpointUNet(net), 70)
        self.sde.gradient_mode = "direct"
        self.reader = reader
        self.seed = seed
        self.count = 0

    def image(self, x):
        seed = self.seed+self.count
        self.count += 1
        return self.sde(x, noise=reference.gaussian(x.shape, seed, x), brownian_entropy=seed+1000000)

    def __call__(self, x):
        return self.reader(self.image(x))


def benchmark(cfg, device, batch):
    """Time a real 70-step gradient without using any test data."""
    data = development(cfg)
    guide, best = auxiliary(cfg, data, device)
    reader, _ = res.frozen_reader(cfg, data, device)
    net, process, prior = sampling.prior(cfg, device)
    settings = cfg["agdm"]
    selection, temp = fixed.locked(cfg, best, prior)
    sampler = sampling.DDPM(net, process, guide, settings)
    bank = protocol.policies(selection, settings)
    subset = res.read_json(folder(cfg)/"validation.json")["calibration"]["ids"]
    val = data["val"]
    idx = [val.ids.index(sid) for sid in subset[:batch]]
    x, y = val.observed[idx].to(device), val.labels[idx].to(device)
    result = dict(n=len(x), levels=sampler.plan["levels"], weights=best["sha256"], times={})
    for name in ("ddpm", "agdm", "joint", "sar_both"):
        model = Draws(sampler, reader, bank[name], temp, 175050)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        leaf = x.detach().requires_grad_(True)
        loss = F.cross_entropy(model(leaf), y, reduction="sum")
        g, = torch.autograd.grad(loss, leaf)
        norms = g.flatten(1).norm(dim=1)
        if not g.isfinite().all() or not (norms > 0).all():
            raise ValueError(f"Check the attack gradient: {norms}")
        torch.cuda.synchronize()
        t1 = perf_counter()
        with torch.no_grad():
            # Compare on exactly the same field. Different fields enter the actual EOT.
            repeat = Draws(sampler, reader, bank[name], temp, 175050)
            normal = F.cross_entropy(repeat(x), y, reduction="sum")
        torch.cuda.synchronize()
        point = dict(grad_sec=t1-t0, forward_sec=perf_counter()-t1, grad_norm=norms.tolist(),
                     ce=float(loss.detach()), inference_ce=float(normal),
                     peak_mib=torch.cuda.max_memory_allocated()/2**20)
        torch.testing.assert_close(loss.detach(), normal, atol=1.e-5, rtol=1.e-5)
        result["times"][name] = point
        print("full gradient", name, point, flush=True)
        atomic_json(folder(cfg)/f"benchmark_{batch}.json", result)


@torch.no_grad()
def score(model, adv, clean, y, readers, aux, draws):
    logits, rows = [], []
    for _ in range(draws):
        image = model.image(adv)
        logits.append(model.reader(image))
        columns = metrics.evaluate_images(image, clean, adv, adv, y, readers, aux)
        columns.pop("delta_base255")
        rows.append(columns)
    scores = torch.stack(logits)
    direct = aux(adv).argmax(1)
    return dict(repeats=rows, mean_logits=scores.mean(0).argmax(1).tolist(),
                hit_rate=(scores.argmax(2) == y).float().mean(0).tolist(),
                auxiliary_input=direct.tolist(), input_model=model.reader(adv).argmax(1).tolist(),
                linf=(clean-adv).abs().flatten(1).max(1).values.tolist())


def evaluate(cfg, device, settings, *, methods, count, run_id):
    if not run_id.isidentifier() or not methods or not 0 < count <= 200 or count%10:
        raise ValueError("Use a run label and balanced groups of 10")
    data = development(cfg)
    aux, best = auxiliary(cfg, data, device)
    readers, reader_digests = protocol.readers(cfg, data, device)
    reader = readers["resnet18"]
    unet, process, native = sampling.prior(cfg, device)
    selection, temp = fixed.locked(cfg, best, native)
    bank = protocol.policies(selection, cfg["agdm"])
    if (set(methods)-set(bank)-{"diffpure_70"}
            or any(n.endswith(("ordinary", "random", "matched")) for n in methods)):
        raise ValueError("Use genuine per-image robust-reference methods only")
    batch, seed = settings["batch"], settings["seed"]
    attack = settings["attack"]
    budget = attack["restarts"]*(attack["steps"]+1)*attack["eot"]
    if (budget >= 10000 or attack["eot"] < 2 or settings["draws"] < 2 or count%batch
            or attack["norm"] != "linf" or abs(attack["epsilon"]-8/255)>1e-9):
        raise ValueError("Invalid EOT budget, radius or batch")
    sampler = sampling.DDPM(unet, process, aux, cfg["agdm"])
    test, _, _ = protocol.cp.cohort(cfg)
    registered = res.read_json(protocol.cp.TABLES/"protocol.json")
    if (json_hash(test.ids) != registered["test_ids"]
            or res.tensor_digest([test.clean, test.labels]) != registered["clean"]):
        raise ValueError("Unregistered test set")
    root = folder(cfg)/"adaptive"/run_id
    label = dict(scope="exact_discrete_PGD_EOT", settings=settings, selection=selection, temperature=temp,
                 methods=methods, sde=dict(solver="Euler", gradient="direct", levels=70),
                 readers=reader_digests, auxiliary=best, prior=native, ids=test.ids[:count], y=test.labels[:count].tolist(),
                 sampling=cfg["agdm"]["sampling"], observation=cfg["agdm"]["observation"],
                 code={m.__name__.split(".")[-1]: file_hash(m.__file__)
                       for m in (sampling, reference, guidance, metrics, pgd)}, implementation=file_hash(__file__),
                 arithmetic=arithmetic_identity(), policies={k: asdict(p) for k, p in bank.items()})
    fixed.archive(root/"protocol.json", label)
    total = count//batch
    for j in range(total):
        left = j*batch
        x, y = (t[left:left+batch].to(device) for t in (test.clean, test.labels))
        for name in methods:
            dest = root/name/f"{j:03d}.json"
            if dest.is_file():
                continue
            t0 = perf_counter()
            # Pair random starts and fields across variants, not adversarial images.
            start_seed = seed+j*10000
            torch.manual_seed(start_seed)
            def make_stream(offset):
                if name == "diffpure_70":
                    return SDEDraws(cfg, unet, reader, start_seed+offset)
                return Draws(sampler, reader, bank[name], temp, start_seed+offset)
            defense = make_stream(1)
            adv = pgd.pgd_eot(defense, x, y, attack)
            if defense.count != budget or not adv.isfinite().all() or not 0 <= adv.min() <= adv.max() <= 1:
                raise ValueError("Invalid EOT path")
            fresh = make_stream(3000000)
            rows = score(fresh, adv, x, y, readers, aux, settings["draws"])
            avg = sum(rows["hit_rate"])/batch
            point = dict(method=name, start=left, n=batch, seed=start_seed, model_calls=budget,
                         seconds=perf_counter()-t0, digest=res.tensor_digest([adv]), **rows)
            atomic_json(dest, point)
            print(f"{name} {j+1}/{total}: single-draw mean {avg:.3f}, {point['seconds']:.1f}s", flush=True)
            if name == "diffpure_70":
                gc.collect()
