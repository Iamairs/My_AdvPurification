"""单卡顺序执行局部响应对照，验证外部缓存后只保存末图和逐图统计。"""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"src"))
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import protocol as p, sampler as s


def rms(u):
    return u.square().flatten(1).mean(1).sqrt()


def forecast(purifier, plan, x, z, clean, readers, obs):
    out = purifier.run(x, z, plan, obs)
    metrics = p.ev.stats(out, clean, x, readers)
    if plan.needs_reference:
        amp = s.amplitude(x, obs, plan)
        metrics.update(direction=255*rms(s.direction(obs, plan)), field_rms=rms(amp),
                       realized_rms=rms(amp*z), risk_mean=s.risk_amplitude(obs, plan.window).flatten(1).mean(1))
    return out, metrics


@torch.no_grad()
def evaluate(split, requested):
    options, plans = p.settings()
    selected = requested or options[split]
    if len(selected) != len(set(selected)) or not set(selected) <= set(options[split]):
        raise ValueError("只能执行已登记且不重复的对照")
    device = p.base.device()
    cfg, data, chips, groups, source, out = p.input_table(split)
    readers = p.ev.networks(cfg, data, device)
    start = time.monotonic()
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != source["arithmetic"]:
            raise RuntimeError("数值策略不同")
        meta = p.protocol(split, source, policy, __file__)
        p.bind(out, meta)
        batch = meta["batch"]
        slices = [slice(i, i+batch) for i in range(0, len(chips), batch)]
        print(split, len(chips), list(groups), selected, "seed", meta["seed"], flush=True)
        # 只在同一微调权重、时间网格和输入下共用 4 次探针，禁止跨批复用响应。
        for prior in dict.fromkeys(plans[m].prior for m in selected):
            names = [m for m in selected if plans[m].prior == prior]
            network, process = p.base.audited(cfg, prior, device)
            purifier = s.Purifier(network, process).eval()
            table = defaultdict(list)
            for key, observed in groups.items():
                todo = []
                for name in names:
                    path, stamp = p.target(out, meta, name, plans[name], key)
                    if not path.with_suffix(".json").exists():
                        todo.append(name)
                outputs, values = defaultdict(list), defaultdict(list)
                if todo:
                    for j, slc in enumerate(slices):
                        x = observed[slc].to(device)
                        clean = chips.clean[slc].to(device)
                        torch.cuda.manual_seed(meta["seed"]+j)
                        z = torch.randn_like(x)
                        probes = {}
                        for name in todo:
                            plan = plans[name]
                            which = (plan.level, plan.probe)
                            if plan.needs_reference and which not in probes:
                                probes[which] = purifier.observe(x, z, plan)
                            y, info = forecast(purifier, plan, x, z, clean, readers, probes.get(which))
                            outputs[name].append(y.cpu())
                            values[name].append({k: v.cpu() for k, v in info.items()})
                        print(f"{prior} {key} {j+1}/{len(slices)} {len(todo)} variants "
                              f"{time.monotonic()-start:.1f}s", flush=True)
                for name in names:
                    plan = plans[name]
                    if name in todo:
                        path, stamp = p.target(out, meta, name, plan, key)
                        scores = {k: torch.cat([part[k] for part in values[name]]) for k in values[name][0]}
                        record = dict(output=torch.cat(outputs[name]), scores=scores)
                        p.ev.cross.stamped_save(path, record, stamp)
                    data_row = p.read(out, meta, name, plan, key)
                    info = p.ev.summarize(data_row["scores"], chips.labels, "resnet18")
                    print(f"{name} {key}: {info['origin']}/{len(chips)}, other {info['others']:.4f}, "
                          f"RMSE {info['rmse']:.3f}, SSIM {info['ssim']:.4f}, bright {info['bright_iou']:.4f}, "
                          f"elapsed {time.monotonic()-start:.1f}s", flush=True)
                    table[name].append(dict(group=key, **info))
            for name, rows in table.items():
                p.base.save_csv(out/name/"summary.csv", rows)
            del network, purifier
        print("peak allocated GB", round(torch.cuda.max_memory_allocated()/1.e9, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("pilot", "test"))
    parser.add_argument("--plans", nargs="+")
    args = parser.parse_args()
    evaluate(args.split, args.plans)
