"""Matched fixed-noise vs random-time U-Net training. Only the denoiser's noise output is used."""
import copy
import hashlib
import os
import sys
import time

import torch

from common import (DOC, OUT, begin, gpu_memory, json_hash, load, paths, read, save, sha, valid, write_rows)
from advpur.common.models import diffusion

ROOT = OUT/"capacity"
SEEDS = (42025, 42026, 42027)
MODES = ("fixed", "varied")
STEPS = 25000
BATCH = 16
EMA = .9999**8
INTERVAL = 2500


def order(n, seed):
    rng = torch.Generator().manual_seed(seed+50000)
    count = STEPS*BATCH
    return torch.cat([torch.randperm(n, generator=rng) for _ in range((count+n-1)//n)])[:count].reshape(-1, BATCH)


def fingerprint(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def protocol(spec, device):
    model = spec["config"]["diffusion"]["model"]
    return dict(train=spec["splits"]["train"], n=2334, model=model, params=23777218, modes=list(MODES),
                seeds=list(SEEDS), steps=STEPS, batch=BATCH, observations=STEPS*BATCH, ema=EMA,
                objective="epsilon_only", fixed=180, random_range=[1, 1000], grad_norm=1., lr=.0001,
                weight_decay=0., amp="bf16", optimizer="AdamW_fused", deterministic=True, checkpoint=INTERVAL,
                device=device, torch=str(torch.__version__), script=sha(__file__), code=sha(diffusion.__file__))


def checkpoint(meta, mode, seed, step):
    path = ROOT/f"{mode}_{seed}"/f"slot{(step//INTERVAL)%2}.pt"
    return path, [json_hash(meta), mode, seed, step]


def latest(meta, mode, seed):
    for step in range(STEPS, 0, -INTERVAL):
        path, identity = checkpoint(meta, mode, seed, step)
        if path.exists() and path.with_suffix(".json").exists() and read(path.with_suffix(".json"))["identity"] == identity:
            if valid(path, identity):
                return load(path, identity)
    return None


def train(clean, meta, device, seed, mode):
    start_time = time.monotonic()
    torch.manual_seed(seed)
    model, process = diffusion.build_diffusion(meta["model"], device)
    model.train()
    params = list(model.parameters())
    assert sum(p.numel() for p in params) == meta["params"] and process.num_timesteps == 1000
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema_params = list(ema.parameters())
    detached = [p.detach() for p in params]
    optim = torch.optim.AdamW(params, lr=meta["lr"], weight_decay=0., fused=True)
    ids = order(len(clean), seed)
    noise = torch.Generator(device=device).manual_seed(seed+100000)
    times = torch.Generator(device=device).manual_seed(seed+200000)
    stamp = dict(initial=fingerprint(params), order=fingerprint([ids]))
    shadow = torch.Generator(device=device).manual_seed(seed+100000)
    stamp["first_noise"] = fingerprint([torch.randn((BATCH, 1, 128, 128), generator=shadow, device=device)])
    if mode == "varied":
        path, key = checkpoint(meta, "fixed", seed, STEPS)
        original = load(path, key)
        assert original["stamp"] == stamp
        del original
    previous = latest(meta, mode, seed)
    start, trace, elapsed = 0, [], 0.
    if previous is not None:
        assert previous["stamp"] == stamp
        start, trace, elapsed = previous["step"], previous["trace"], previous["elapsed"]
        model.load_state_dict(previous["model"])
        ema.load_state_dict(previous["ema"])
        optim.load_state_dict(previous["optimizer"])
        noise.set_state(previous["noise"])
        times.set_state(previous["times"])
        del previous
    signal = torch.tensor(process.alphas_cumprod**.5, dtype=torch.float32, device=device)
    gaussian = torch.tensor((1.-process.alphas_cumprod)**.5, dtype=torch.float32, device=device)
    const = torch.full((BATCH,), 179, dtype=torch.long, device=device)
    data = clean.to(device)*2-1
    indices = ids.to(device)
    total = torch.zeros(3, device=device)
    print(mode, seed, "starting", start, "allocated", gpu_memory(device), flush=True)
    for step in range(start+1, STEPS+1):
        x = data[indices[step-1]]
        t = const if mode == "fixed" else torch.randint(1000, (BATCH,), generator=times, device=device)
        eps = torch.randn(x.shape, generator=noise, device=device)
        z = signal[t, None, None, None]*x+gaussian[t, None, None, None]*eps
        if step == 1:
            torch.testing.assert_close(z, process.q_sample(x, t, noise=eps), atol=0, rtol=0)
            assert fingerprint([eps]) == stamp["first_noise"]
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(z, t)
            loss = torch.nn.functional.mse_loss(p[:, :1].float(), eps)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, meta["grad_norm"])
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, detached, 1.-EMA)
            total.add_(torch.stack([loss.detach(), norm, t.float().mean()]))
        if step % 250 == 0:
            metrics = (total/250).tolist()
            if not (0 < metrics[0] < 5 and 0 <= metrics[1] < 1e5):
                raise ValueError(f"Unstable loss or gradient at step {step}")
            current = elapsed+time.monotonic()-start_time
            row = dict(mode=mode, seed=seed, step=step, mean_loss=metrics[0], preclip=metrics[1], mean_index=metrics[2],
                       seconds=round(current, 3), peak_reserved_mib=gpu_memory(device))
            trace.append(row)
            total.zero_()
            write_rows(ROOT/f"{mode}_{seed}"/"trace.csv", trace)
            if step == 250 or step % 1000 == 0:
                print(mode, seed, step, round(metrics[0], 5), round(current, 1), row["peak_reserved_mib"], flush=True)
        if step % INTERVAL == 0:
            path, identity = checkpoint(meta, mode, seed, step)
            save(path, dict(step=step, model=model.state_dict(), ema=ema.state_dict(), optimizer=optim.state_dict(),
                            noise=noise.get_state(), times=times.get_state(), stamp=stamp, trace=trace, elapsed=current),
                 identity)
            if not valid(path, identity):
                raise ValueError("Invalid training checkpoint")
    final, identity = checkpoint(meta, mode, seed, STEPS)
    assert valid(final, identity)
    info = dict(mode=mode, seed=seed, step=STEPS, **stamp, final_noise_state=fingerprint([noise.get_state()]),
                ema=fingerprint(ema_params), sha256=sha(final), reserved=gpu_memory(device))
    return trace, info


def main(device, *seeds):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    spec = begin(device, .25)
    ds = paths.split(spec, "train")
    assert len(ds) == 2334 and torch.cuda.is_bf16_supported()
    clean = torch.stack([ds[i][0] for i in range(len(ds))])
    meta = protocol(spec, device)
    paths.write_once(DOC/"capacity.json", meta)
    for seed in ([int(v) for v in seeds] or SEEDS):
        if seed not in SEEDS:
            raise ValueError("Unknown paired seed")
        histories, checks = [], []
        for mode in MODES:
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info(device)[0] < 6200*2**20:
                raise RuntimeError("Insufficient GPU space to start the next model")
            torch.cuda.reset_peak_memory_stats(device)
            trace, info = train(clean, meta, device, seed, mode)
            checks.append(info)
            histories.extend(trace)
        for k in ("initial", "order", "first_noise", "final_noise_state"):
            if checks[0][k] != checks[1][k]:
                raise ValueError(f"Unpaired initialization, sample order or noise at {k}")
        write_rows(DOC/f"capacity_{seed}_trace.csv", histories)
        write_rows(DOC/f"capacity_{seed}_models.csv", checks)


if __name__ == "__main__":
    main(*sys.argv[1:])
