"""从本地按批缓存提取仅含逐图标量、ID 和预测的可复核小表，不导出权重或整批图片。"""
from __future__ import annotations

import csv
import gzip
import io
import os
from pathlib import Path
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import torch

root = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, json_hash, file_hash
from advpur.research.local_reliability import protocol as p
from scripts.research.local_reliability import report
from scripts.research.local_reliability.adaptive import cohort as c, holdout as h


def write_compressed(path, rows):
    """浮点记录保留 9 位有效数字，足以原样恢复 float32。"""
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def export():
    torch.set_num_threads(2)
    cfg, data, opts, chips, groups, pred, meta = c.load()
    spec = h.identity(opts, meta)
    folder = p.resolve_path(opts["output"])
    if p.base.read_json(folder/"protocol.json") != spec:
        raise ValueError("方案或版本与存档不一致")
    rows, signals = [], []
    hashes, audits = {}, {}
    batch = opts["batch"]
    for key, inputs in groups.items():
        source = "resnet18" if key == "clean" else key.split("/")[0]
        for j, i in enumerate(range(0, len(chips), batch)):
            info = h.load(folder, spec, key, j)
            if (hashes.setdefault(j, info["field"]) != info["field"]
                    or info["input_hash"] != p.dc.digest([inputs[i:i+batch]])):
                raise ValueError(("随机场或输入不一致", key, j))
            if j == 0:
                record = info["audit"]
                if record["replayed"] != batch or record["max_abs"] > 5.e-5 or record["label_diff"]:
                    raise ValueError("分组合成与直接调用不一致")
                audits[key] = record
            for name, image in info["images"].items():
                rmse = (image-chips.clean[i:i+batch]).flatten(1).square().mean(1).sqrt()*255
                torch.testing.assert_close(rmse, info["scores"][name]["rmse"], atol=2.e-5, rtol=0.)
            for t in range(batch):
                index = i+t
                flags = info["signal"]
                signals.append(dict(group=key, index=str(index),
                               **{k: format(float(v[t]), ".9g") for k, v in flags.items()}))
                for name in h.METHODS:
                    values = info["scores"][name]
                    if key != "clean" and name == "raw" and values[source][t] != pred[key][index]:
                        raise ValueError("原输入预测与包内记录不同")
                    rows.append(dict(group=key, index=index, label=int(chips.labels[index]), method=name,
                                     predictions="|".join(str(int(values[k][t])) for k in report.READERS),
                                     **{k: format(float(values[k][t]), ".9g") for k in h.METRICS}))
    path = c.DOC/"per_image.csv.gz"
    write_compressed(path, rows)
    report.save(c.DOC/"signals.csv", signals)
    first, _ = c.sampled.cohort(cfg)
    if json_hash(first.ids) != meta["excluded"][0]:
        raise ValueError("最早排除组与登记的 ID 不同")
    record = dict(identity=spec, protocol_sha256=json_hash(spec), replay=audits,
                  excluded_sample200=first.ids, signals_sha256=json_hash(signals),
                  field_sha256=[hashes[i] for i in range(len(hashes))],
                  table_sha256=file_hash(path), per_image_count=len(rows))
    atomic_json(c.DOC/"protocol.json", record)
    print(c.DOC, len(rows), "条结果", len(signals), "个输入", audits)


if __name__ == "__main__":
    export()
