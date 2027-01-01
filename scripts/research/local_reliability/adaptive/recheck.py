"""预先指定的中间纹理方案。40 个新 ID，另列小样本，绝不合并到 200 张主表。"""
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
from advpur.research.local_reliability import adaptive as a, consensus, moment_restore as m, protocol as p
from advpur.research.local_reliability import routing, sampler as s, shrinkage, texture_direction as d
from advpur.research.local_reliability import trajectory_texture as tr
from scripts.research.local_reliability import report
from scripts.research.local_reliability.adaptive import cohort as c, holdout

BLOCKED = "59307a69736d3fdb0c7e2fd18badb73dd94c393f4402d2a90ca6d1814a5d195e"
NEXT = "10000ebd0cccd5229f1d71db6cdc4e7c1126d86c21f3e184ccb01d4901d23a92"
DOC = c.DOC.parent/"recheck"
METHODS = ("raw","positive120","contrast120","local120","path119","path63","restart63","direct63")


def subset():
    opts = c.settings()
    cfg = p.base.configuration()
    splits = p.base.development(cfg)
    archive, previous, identity = c.select(cfg, splits, opts)
    parent = p.base.read_json(c.DOC/"protocol.json")
    meta = parent["identity"]["cohort"]
    if any(meta[k] != v for k,v in identity.items()) or parent["identity"]["opts"] != opts:
        raise ValueError("首轮样本身份变化")
    blocked = (parent["excluded_sample200"]+p.base.read_json(p.ev.cross.TABLES/"protocol.json")["ids"]
               +p.base.read_json(p.DOC/"results/test/protocol.json")["meta"]["ids"]+previous.ids)
    ids = p.ev.cross.select(archive.ids, archive.labels, list(map(int,archive.evaluation)), blocked, per_class=4)
    if (json_hash(blocked) != BLOCKED or json_hash(ids) != NEXT or len(set(blocked+ids)) != 840
            or set(ids).intersection(splits["train"].ids+splits["val"].ids)):
        raise ValueError("ID 变化或有重叠")
    pos = [archive.index[k] for k in ids]
    chips = c.resources.Chips(torch.from_numpy(archive.clean[pos]),
            torch.from_numpy(archive.labels[pos]).long(),ids,{})
    if not torch.equal(chips.labels, torch.arange(10).repeat(4)):
        raise ValueError("类别分布改变")
    groups, predictions = {"clean":chips.clean}, {}
    for group in opts["routes"][1:]:
        source, name = group.split("/")
        inputs, pred, record = c.sampled.fetch(archive, chips, source, meta["readers"][source], name)
        if any(meta["archives"][group][k] != v for k,v in record.items()):
            raise ValueError("攻击缓存改变")
        groups[group], predictions[group] = inputs, pred
    record = dict(scope="40 fresh chips, descriptive check only", prior_protocol=json_hash(parent["identity"]),
               blocked=BLOCKED, ids=ids, ids_sha256=NEXT, labels=chips.labels.tolist(),
               methods=list(METHODS), groups=list(groups), reader_order=list(report.READERS),
               prior=opts["prior"], step=63, level=120, window=5, seed=opts["seed"], batch=opts["batch"],
               inputs={k:p.dc.digest([x]) for k,x in groups.items()},
               correct={k:int(v.eq(chips.labels).sum()) for k,v in predictions.items()},
               code=p.dc.code_hashes(__file__,tr.__file__,d.__file__,c.__file__,holdout.__file__,m.__file__,
                            a.__file__,consensus.__file__,s.__file__,routing.__file__,shrinkage.__file__))
    return cfg,splits,chips,groups,predictions,record


def candidates(chain, y, z):
    low = a.observe(chain,y,z,1)
    pos,neg,states = tr.intermediate(chain,y,z,low,[119,63])
    v = m.measure(pos, neg)
    def form(direction):
        return d.project(direction,v.mu,v.var+v.lost)
    return dict(raw=y, positive120=pos, contrast120=v.restored(), local120=routing.local_output(pos,neg),
                path119=form(states[119]), path63=form(states[63]),
                restart63=form(tr.restart(chain,y,z,low,63)),
                direct63=form((y+a.observe(chain,y,z,63).even).clamp(0,1)))


@torch.no_grad()
def main():
    device = p.base.device()
    cfg,splits,chips,groups,predictions,record = subset()
    chain = s.Purifier(*p.base.audited(cfg,record["prior"],device)).eval()
    if s.Schedule(chain.process,120).grid[9] != 63:
        raise ValueError("第十个时刻发生变化")
    classifiers = p.ev.networks(cfg,splits,device)
    rows, hashes = [], {}
    batch = record["batch"]
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        if policy != p.base.read_json(c.DOC/"protocol.json")["identity"]["cohort"]["arithmetic"]:
            raise ValueError("浮点策略改变")
        for group,inputs in groups.items():
            source = "resnet18" if group == "clean" else group.split("/")[0]
            for j,i in enumerate(range(0,len(chips),batch)):
                sl = slice(i,i+batch)
                x, y = chips.clean[sl].to(device), inputs[sl].to(device)
                torch.cuda.manual_seed(record["seed"]+j)
                z = torch.randn_like(y)
                signature = p.dc.digest([z])
                if hashes.setdefault(j,signature) != signature:
                    raise ValueError("随机场改变")
                images = candidates(chain,y,z)
                if tuple(images) != METHODS:
                    raise ValueError("候选处理发生改变")
                if j == 0:
                    ref = tr.purify(chain,y,z,step=63,source="path",variance="terminal")
                    torch.testing.assert_close(ref,images["path63"],atol=0,rtol=0)
                for method,values in holdout.scores(images,x,y,classifiers).items():
                    if group in predictions and method == "raw" and not torch.equal(values[source],predictions[group][sl]):
                        raise ValueError("原判读与缓存不一致")
                    for k in range(len(x)):
                        rows.append(dict(group=group,index=i+k,method=method,label=int(chips.labels[i+k]),
                                   predictions="|".join(str(int(values[r][k])) for r in report.READERS),
                                   **{r:float(values[r][k]) for r in holdout.METRICS}))
            print(group,"complete",len(rows),"rows",flush=True)
    record.update(field_sha256=[hashes[k] for k in range(len(hashes))], replay_per_group=batch)
    report.save(DOC/"per_image.csv",rows)
    atomic_json(DOC/"protocol.json",record)


if __name__ == "__main__":
    main()
