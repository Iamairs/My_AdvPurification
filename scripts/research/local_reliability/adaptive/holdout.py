"""固定后逐批评估。先校验已有输入和代码，保存可恢复的局部小表及少量浮点实例。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import json_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import adaptive as a, consensus as co, moment_restore as m
from advpur.research.local_reliability import path_control as pc, protocol as p, refinement as ref, routing as rt
from advpur.research.local_reliability import sampler as s, shrinkage as sh
from scripts.research.local_reliability import report
from scripts.research.local_reliability.adaptive import cohort as c

METHODS = ("raw", "plain120", "positive20", "positive60", "positive120", "mirror120",
           "mean120", "contrast120", "local120", "local60", "unscaled120", "uniform120", "shift120",
           "adaptive", "gate_positive", "gate20_120", "no_floor", "amplitude_only")
EXTRA = ("local_sd", "sd_error", "local_mean_error", "change")
METRICS = (*report.QUALITY, *EXTRA)


def identity(opts, meta):
    return dict(scope="MSTAR linear, fixed archives, disjoint from three prior samples",
                opts=opts, cohort=meta, methods=list(METHODS), metrics=list(METRICS),
                cross_code=p.dc.code_hashes(p.ev.cross.__file__),
                code=p.dc.code_hashes(__file__, c.__file__, c.CFG, a.__file__, co.__file__, m.__file__,
                       pc.__file__, p.__file__, ref.__file__, rt.__file__, s.__file__, sh.__file__, p.ev.__file__,
                       Path(p.ev.__file__).parents[2]/"semantic_reverse/paired_path.py",
                       Path(p.ev.__file__).parents[2]/"reference_mechanism/image_measures.py"))


def scenarios(chain, y, z):
    diagnostic = a.observe(chain, y, z, rt.INDEX)
    signal = a.rms(diagnostic.even)*255
    variation = a.rms(diagnostic.odd)*255
    high = rt.strong_mask(diagnostic)
    outside = signal > rt.CUTOFF
    probe = a.observe(chain, y, z, 1)
    low = pc.run(chain, y, z, pc.PathSpec(20), obs=probe)
    mid, other = co.paired_outputs(chain, y, z, probe, 60)
    pos, neg = co.paired_outputs(chain, y, z, probe, 120)
    plain = pc.run(chain, y, z, pc.PathSpec(120, scale=0))
    local60 = rt.local_output(mid, other)
    v = m.measure(pos, neg, rt.WINDOW)
    w = sh.weight(v, "negative")
    local120 = sh.texture(v, w, rt.WINDOW)
    amplitude = ref.norm(w*v.half)

    def matched(field):
        scale = amplitude/ref.norm(field*v.half)
        return sh.texture(v, field*scale, rt.WINDOW)

    variants = dict(raw=y, plain120=plain, positive20=low, positive60=mid,
                    positive120=pos, mirror120=neg, mean120=v.center, contrast120=v.restored(),
                    local120=local120, local60=local60, unscaled120=(v.center+w*v.half).clamp(0, 1),
                    uniform120=matched(torch.ones_like(w)), shift120=matched(s.shifted(w)),
                    adaptive=rt.choose(high, local60, local120), gate_positive=rt.choose(high, mid, pos),
                    gate20_120=rt.choose(high, low, pos), no_floor=rt.choose(signal < variation, local60, local120),
                    amplitude_only=rt.choose(outside, local60, local120))
    if tuple(variants) != METHODS:
        raise ValueError("分组方案有改变")
    mask = y.new_tensor(1.)*high
    details = dict(signal=signal, variation=variation, high=mask, weight=w.flatten(1).mean(1),
                   held_rms=amplitude.flatten()*255, alignment=a.cosine(probe.even, diagnostic.even))
    return variants, details


def local_stats(image):
    mu, var = m.moments(image, rt.WINDOW)
    return mu*255, var.sqrt()*255


def scores(outputs, x, observed, readers):
    truth_mu, truth_sd = local_stats(x)
    result = {}
    for name, image in outputs.items():
        values = p.ev.stats(image, x, observed, readers)
        mu, sd = local_stats(image)
        mean = lambda v: v.flatten(1).mean(1)
        values.update(local_sd=mean(sd), sd_error=mean((sd-truth_sd).abs()),
                      local_mean_error=mean((mu-truth_mu).abs()))
        result[name] = {k: values[k].cpu() for k in (*report.READERS, *METRICS)}
    return result


def target(folder, spec, group, batch):
    name = group.replace("/", "__")
    return folder/name/f"batch{batch:02}.pt", dict(protocol=json_hash(spec), route=group, batch=batch)


def load(folder, spec, key, j):
    return p.ev.cross.cached(*target(folder, spec, key, j))


@torch.no_grad()
def run():
    dev = p.base.device()
    cfg, data, opts, chips, groups, pred, meta = c.load()
    readers = p.ev.networks(cfg, data, dev)
    chain = s.Purifier(*p.base.audited(cfg, opts["prior"], dev)).eval()
    spec = identity(opts, meta)
    out = p.resolve_path(opts["output"])
    p.bind(out, spec)
    batch = opts["batch"]
    start = time.monotonic()
    current = 0
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != meta["arithmetic"]:
            raise ValueError("计算条件改变")
        for key, x in groups.items():
            reader = "resnet18" if key == "clean" else key.split("/")[0]
            records = []
            for j, i in enumerate(range(0, len(chips), batch)):
                file, stamp = target(out, spec, key, j)
                slc = slice(i, i+batch)
                if not file.with_suffix(".json").exists():
                    y, clean = x[slc].to(dev), chips.clean[slc].to(dev)
                    torch.cuda.manual_seed(opts["seed"]+j)
                    z = torch.randn_like(y)
                    outputs, info = scenarios(chain, y, z)
                    audit = {}
                    if j == 0:
                        ref_out, level = rt.purify(chain, y, z, return_level=True)
                        torch.testing.assert_close(level, 60+60*info["high"].long(), atol=0, rtol=0)
                        difference = float((ref_out-outputs["adaptive"]).abs().max())
                        prediction_diff = sum(int((net(ref_out).argmax(1) != net(outputs["adaptive"]).argmax(1)).sum())
                                              for net in readers.values())
                        if difference > 5.e-5 or prediction_diff:
                            raise ValueError(("分组与直接运行不一致", difference, prediction_diff))
                        torch.testing.assert_close(chain(y, z, s.Plan(prior=opts["prior"], level=120,
                                                   reference="positive", field="uniform")),
                                                   outputs["positive120"], atol=0, rtol=0)
                        audit = dict(replayed=batch, max_abs=difference, label_diff=prediction_diff)
                    stats = scores(outputs, clean, y, readers)
                    images = {}
                    if key in opts["retained_routes"]:
                        images = {name: outputs[name].cpu() for name in opts["previews"]}
                    values = dict(scores=stats, signal={k:v.cpu() for k, v in info.items()}, images=images,
                                  field=p.dc.digest([z]), input_hash=p.dc.digest([y]), audit=audit)
                    p.ev.cross.stamped_save(file, values, stamp)
                    current += batch
                value = load(out, spec, key, j)
                if value["input_hash"] != p.dc.digest([x[slc]]):
                    raise ValueError("固定输入缓存改变")
                if key in pred and not torch.equal(value["scores"]["raw"][reader], pred[key][slc]):
                    raise ValueError(("判读与缓存不一致", key, j))
                records.append(value["scores"])
                if (j+1) % 5 == 0:
                    print(key, i+batch, "/", len(chips), "elapsed", round(time.monotonic()-start, 1), "s",
                          "peak_MiB", round(torch.cuda.max_memory_allocated()/2**20), flush=True)
            print(key, {name: int(torch.cat([q[name][reader] for q in records]).eq(chips.labels).sum())
                        for name in ("raw","positive20","positive60","positive120","local120","local60","adaptive")}, flush=True)
    print("complete", current, "new inputs", flush=True)


if __name__ == "__main__":
    run()
