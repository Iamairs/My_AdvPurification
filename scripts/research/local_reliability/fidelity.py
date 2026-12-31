"""复用已核验的末图，判别弱定位、逐图等幅和频率对照。"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import gzip
import io
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import fidelity as f, protocol as p, sampler as s
from scripts.research.local_reliability import coupling_report as analysis, report as rep, transfer


def common(tab):
    return (p.resolve_path("outputs/local_reliability/fidelity_v2")/tab.split,
            dict(earlier=json_hash(transfer.binding(tab)[1]), variants=list(f.PLANS), window=5,
                 fraction=.15, runner=p.dc.code_hashes(__file__),
                 code=p.dc.code_hashes(f.__file__, rep.__file__, analysis.__file__)))


def target(tab, name, key):
    out, meta = common(tab)
    return out/name/(key.replace("/", "__")+".pt"), dict(protocol=json_hash(meta), name=name, group=key)


def read(tab, name, key):
    path, stamp = target(tab, name, key)
    return p.ev.cross.cached(path, stamp)


def rms(x):
    return 255*x.square().flatten(1).mean(1).sqrt()


@torch.no_grad()
def generate(tab):
    dev = p.base.device()
    cfg, data, chips, groups, cohort, _ = p.input_table(tab.split)
    nets = p.ev.networks(cfg, data, dev)
    chain = s.Purifier(*p.base.audited(cfg, "direct75_20", dev)).eval()
    folder, meta = common(tab)
    p.bind(folder, meta)
    batch = tab.meta["batch"]
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != cohort["arithmetic"]:
            raise ValueError("计算策略改变")
        for key, values in groups.items():
            todo = [m for m in f.PLANS if not target(tab, m, key)[0].with_suffix(".json").exists()]
            if not todo:
                continue
            bases = ("double_probe", "positive", "mirror", "positive_alone", "probe_one")
            old = [analysis.fetch(tab, m, key)["output"] for m in bases]
            images, stats, audits = defaultdict(list), defaultdict(list), {}
            for j, i in enumerate(range(0, len(chips), batch)):
                slc = slice(i, i+batch)
                x, truth = values[slc].to(dev), chips.clean[slc].to(dev)
                torch.cuda.manual_seed(tab.seed+j)
                z = torch.randn_like(x)
                q, plus, minus, low, mean = (t[slc].to(dev) for t in old)
                for name in todo:
                    change = f.residual(x, q, plus, minus, z, low-mean, name)
                    out = (q+change).clamp(0, 1)
                    r = p.ev.stats(out, truth, x, nets)
                    r.update(nominal=rms(change), actual=rms(out-q))
                    if j == 0 and key == tab.groups[1]:
                        check = f.purify(chain, x, z, name)
                        torch.testing.assert_close(check, out, atol=5.e-6, rtol=0)
                        diff = sum(int((net(check).argmax(1) != r[k]).sum()) for k, net in nets.items())
                        audits[name] = dict(max_abs=float((check-out).abs().max()), reader_differences=diff)
                        if diff:
                            raise ValueError((name, audits[name]))
                    images[name].append(out.cpu())
                    stats[name].append({k: v.cpu() for k, v in r.items()})
                print(tab.split, key, f"{i+len(x)}/{len(chips)}", flush=True)
            for name in todo:
                scores = {k: torch.cat([r[k] for r in stats[name]]) for k in stats[name][0]}
                payload = dict(output=torch.cat(images[name]), scores=scores, audit=audits.get(name))
                path, stamp = target(tab, name, key)
                p.ev.cross.stamped_save(path, payload, stamp)
                print(name, key, int((scores["resnet18"] == tab.labels).sum()),
                      round(float(scores["rmse"].mean()), 3), round(float(scores["ssim"].mean()), 4))


def archive(tab):
    folder, meta = common(tab)
    if p.base.read_json(folder/"protocol.json") != meta:
        raise ValueError("干预配置不匹配")
    dst = p.DOC/"results"/("fidelity_"+tab.split)
    dst.mkdir(exist_ok=True, parents=True)
    summary, cases, pairs, items, audits = [], [], [], {}, {}
    refs = ("raw", "direct20", "direct120", "positive", "single", "double_probe", "double_plus", "symmetric")
    raw = {k: tab.load("raw", k) for k in tab.groups}
    label = [rep.group_name(k) for k in tab.groups]
    for name in refs+f.PLANS:
        pieces, normalized = [], []
        for k in tab.groups:
            rec = read(tab, name, k) if name in f.PLANS else analysis.fetch(tab, name, k)
            if k == "clean":
                original = rec
            trial, pred = rep.scores(tab, rec, raw[k], raw["clean"], original)
            pieces.append(trial)
            if name in f.PLANS:
                normalized.append({m: rec["scores"][m].double().numpy() for m in ("nominal", "actual")})
                if k == tab.groups[1]:
                    audits[name] = rec["audit"]
                for j, actual in enumerate(tab.labels.tolist()):
                    cases.append(dict(variant=name, group=rep.group_name(k), index=j, label=actual,
                        predictions="|".join(map(str, pred[:, j].tolist())),
                        **{m: round(float(trial[m][j]), 7) for m in rep.QUALITY},
                        **{m: round(float(normalized[-1][m][j]), 7) for m in ("nominal", "actual")}))
        for group, ids in [(lab, [i]) for i, lab in enumerate(label)]+[("attack_mean", list(range(1, len(label))))]:
            values = rep.combine([pieces[i] for i in ids])
            items[name, group] = values
            row = rep.collapse(name, group, values, tab.plans.get(name))
            for stat in ("nominal", "actual"):
                row[stat] = np.stack([normalized[i][stat] for i in ids]).mean() if normalized else ""
            summary.append(row)
    for group in label+["attack_mean"]:
        for pool in (("limited", "same_energy", "misplaced"), ("weak_noise", "weak_signed"),
                     ("dark", "bright", "dark_shift", "dense", "smooth", "detail", "matched_dark"),
                     ("weak_noise", *f.GAUSSIAN[1:]), ("contrast", "contrast_flat")):
            norms = [row["nominal"] for row in summary if row["variant"] in pool and row["group"] == group]
            if np.ptp(norms) > 1.e-5:
                raise AssertionError((group, pool, norms))
    weights = rep.bootstrap(tab.labels.numpy())
    contrast = [(a, b) for a in ("limited", "weak_noise", "contrast", "dark", "dense", "dark_noise", "matched_dark")
                for b in refs+f.PLANS if a != b]
    for a, b in contrast:
        for group in label+["attack_mean"]:
            stats = rep.paired(items[a, group], items[b, group], weights)
            pairs.append(dict(left=a, right=b, group=group, n_ids=len(tab.labels), **stats))
    reference = {}
    for prefix in ("", "additional_", "coupling_"):
        lookup = dst.parent/(prefix+tab.split)/"summary.csv"
        reference.update({(r["variant"], r["group"]): r for r in csv.DictReader(
            lookup.read_text(encoding="utf-8").splitlines())})
    for row in summary:
        if row["variant"] in refs:
            ref = reference[row["variant"], row["group"]]
            for field in (*rep.METRICS, "correct", "recovered", "recovered_rmse", "recovered_all"):
                if abs(float(row[field])-float(ref[field])) > 1.e-7:
                    raise AssertionError((field, row, ref))
    rep.save(dst/"summary.csv", summary)
    rep.save(dst/"paired.csv", pairs)
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(cases[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(cases)
    (dst/"per_image.csv.gz").write_bytes(gzip.compress(text.getvalue().encode("utf-8"), mtime=0))
    atomic_json(dst/"protocol.json", dict(exploratory=True, identity=meta, protocol_sha256=json_hash(meta),
        earlier=f"../{tab.split}/protocol.json", seed=tab.seed, ids=json_hash(tab.meta["ids"]), audits=audits,
        groups=tab.groups, readers=list(rep.READERS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("pilot", "test"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    tab = rep.Table(args.split)
    if not args.report_only:
        generate(tab)
    archive(tab)
