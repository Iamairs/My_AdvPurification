"""低预算反例与干净片校准。只取已判读的历史原片，标签和配对图仅参与统计。"""
from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import adaptive as a, balance, protocol as p, sampler as s
from advpur.research.diffpure.mstar_linear import sampled, resources
from scripts.research.local_reliability import report, strength
from scripts.research.local_reliability.adaptive import probe


def sources(tab, cfg, n):
    _, archive = sampled.cohort(cfg)
    inputs = {key: strength.record(tab, "raw", key)["output"][:n] for key in ("clean", "pgd", "vit_pgd")}
    chips = resources.Chips(inputs["clean"], tab.labels[:n], tab.meta["ids"][:n], {})
    records = {}
    for short, source in [("pgd4", "resnet18"), ("vit4", "vit_tiny_patch16")]:
        reader = tab.meta["readers"][source]
        images, _, rec = sampled.fetch(archive, chips, source, reader, "pgd_4_255")
        if (rec["attack"]["steps"] != 20 or abs(rec["attack"]["epsilon"]-4/255) > 1.e-8
                or rec["attack"]["norm"] != "Linf" or not rec["attack"]["random_start"]):
            raise ValueError("弱攻击参数变化")
        inputs[short] = images
        records[short] = dict(reader=reader, **rec)
    return inputs, records


@torch.no_grad()
def main():
    dev = p.base.device()
    tab = report.Table("test")
    pilot = report.Table("pilot")
    cfg = p.base.configuration()
    chain = s.Purifier(*p.base.audited(cfg, probe.PRIOR, dev)).eval()
    inputs, metadata = sources(tab, cfg, 40)
    inputs["calibration"] = pilot.load("raw", "clean")["output"]
    inputs["calibration_pgd10"] = pilot.load("raw", pilot.groups[1])["output"]
    results = []
    batch = tab.meta["batch"]
    times = [0, 1, 6, 12, 19, 31]
    meta = dict(prior=probe.PRIOR, pilot=json_hash(pilot.meta), previous=json_hash(tab.meta),
                n_previous=40, batch=batch, inputs={k: p.dc.digest([v]) for k, v in inputs.items()},
                archives=metadata, times=times, sigma255=[255*balance.sigma(chain, t) for t in times],
                code=p.dc.code_hashes(__file__, balance.__file__, a.__file__, s.__file__))
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != tab.meta["arithmetic"] or policy != pilot.meta["arithmetic"]:
            raise ValueError("数值策略与旧实验不一致")
        for key, data in inputs.items():
            seed = pilot.seed if key.startswith("calibration") else tab.seed
            for j, i in enumerate(range(0, len(data), batch)):
                y = data[i:i+batch].to(dev)
                torch.cuda.manual_seed(seed+j)
                z = torch.randn_like(y)
                vals = {}
                for t in times:
                    stats = balance.statistics(a.observe(chain, y, z, t), z, balance.sigma(chain, t))
                    vals.update({f"{k}_{t}": v for k, v in stats.items()})
                for h, row in enumerate(torch.stack(list(vals.values()), 1).cpu().tolist()):
                    results.append(dict(group=key, index=i+h, **dict(zip(vals, row, strict=True))))
            print(key, len(data), flush=True)
    out = probe.DOC/"contrast"
    report.save(out/"measurements.csv", results)
    atomic_json(out/"protocol.json", meta)


if __name__ == "__main__":
    main()
