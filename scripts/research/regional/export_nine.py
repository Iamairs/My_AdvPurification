"""Export only common bridge weights and compact observation models, then replay."""

import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from adaptive_inputs import inputs
from adaptive_protocol import read
from adaptive_report import LOGITS
from adaptive_screen import setup as adaptive_setup
from adaptive_select import noise, noise_stream
from consistency_fit import setup as gate_setup
from learned_select import setup
from nine_compare import settings
from spatial_anchor import existing_image
from spatial_fit import load_evidence
from study import record
from train import config

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.nine_bundle import load_nine, options


def protocol(cfg, tag):
    settings_copy = dict(cfg, nine=dict(cfg["nine"], path=tag, stage="validation"))
    lock, rules, base = settings(settings_copy)
    val = base / "validation"
    meta = read(val / "protocol.json")
    replay = read(val / "replay.json")
    if (
        meta["lock"] != lock
        or meta["tag"] != tag
        or replay["protocol_sha256"] != file_hash(val / "protocol.json")
        or replay["predictions_sha256"] != file_hash(val / "pred_9412.csv")
        or meta["rules"] != cfg["nine"]["rules"]
        or meta["plans"]["9412"] != rules["first"]
        or meta["adjust"] != rules["adjust"]
    ):
        raise ValueError(
            "Complete and verify the two validation paths before exporting"
        )
    names = {}
    for method in rules["first"]:
        for suffix in (
            ["", "_protect", "_gain", "_both"] if method in meta["adjust"] else [""]
        ):
            names[method + suffix] = {"rule": method, "post": suffix}
    result = {
        "eta": lock["eta"],
        "variance": lock.get("variance", "small"),
        "methods": names,
        "validation": file_hash(val / "protocol.json"),
    }
    return result, meta, val


def write_bundle(cfg, dest):
    _, base = adaptive_setup(cfg)
    _, gate = gate_setup(cfg)
    bundle = base / "inference"
    tags = ("original", "learned")
    specs, metas, sources = zip(*(protocol(cfg, tag) for tag in tags), strict=True)
    old, new = metas
    if any(
        old[k] != new[k]
        for k in ("postprocess", "consistency", "ids", "classifier", "data")
    ) or any(
        old["lock"][k] != new["lock"][k]
        for k in ("high", "grid", "prior", "classifier", "model_hashes")
    ):
        raise ValueError("Incompatible paths")
    dest.mkdir(parents=True, exist_ok=True)
    net, digest = load_evidence(cfg, device="cpu")
    post = new["postprocess"]
    cue = new["consistency"]
    files = {
        "policy.json": bundle / "policy.json",
        "cues.pt": gate / "fit.pt",
        "second.pt": resolve_path(cfg["adaptive"]["source_classifier"]),
    }
    if (
        digest != post["net"]
        or file_hash(files["cues.pt"]) != cue["weights"]
        or file_hash(files["second.pt"]) != cue["networks"]["source"]
        or file_hash(files["policy.json"]) != post["policy"]
    ):
        raise ValueError("Changed candidate parameters")
    for name in ["ema.pt", "texture.pt", "classifier.pt"]:
        files[name] = bundle / name
    for name, src in files.items():
        shutil.copyfile(src, dest / name)
    torch.save(net.state_dict(), dest / "spatial.pt")
    spec = {
        "format": "advpur_regional_nine_v1",
        "rules": new["rules"],
        "paths": dict(zip(tags, specs, strict=True)),
        "files": {name: file_hash(dest / name) for name in [*files, "spatial.pt"]},
        "classifier": new["classifier"],
        "source_classifier": cue["networks"]["source"],
        "texture": cue["networks"]["texture"],
        "prior": new["lock"]["prior"],
        "grid": new["lock"]["grid"],
        "high": new["lock"]["high"],
        "gain": post["texture"],
        "protect": post["protection"],
        "spatial": digest,
        "correction": cue["settings"]["correction"],
        "scope": "MSTAR sqrt v3, exploratory transfer, validation-only bundle selection",
    }
    record(dest / "regional.json", spec)
    return dict(zip(tags, sources, strict=True)), spec


@torch.no_grad()
def replay(cfg, folder, source, spec):
    _, views, _, ids, _ = inputs(cfg, "validation")
    reports = {}
    for tag, methods in options(folder).items():
        root = source[tag]
        obs = pd.read_csv(root / "pred_9412.csv")
        observed = obs[obs.view == "pgd10"].set_index(["method", "sample"])
        x = views["pgd10"][:48].cuda()
        path = noise(x, noise_stream(9412), spec["grid"])
        for name in methods:
            pur = load_nine(folder, path=tag, method=name, device="cuda", bf16=True)
            z, maps = pur(x, path, return_maps=True)
            logits = pur.classifier(z).cpu().numpy()
            ref = observed.loc[name].loc[list(ids[:48])]
            np.testing.assert_allclose(logits, ref[LOGITS], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(
                maps["T"].mean((1, 2, 3)).cpu().numpy(),
                ref.mean_T,
                rtol=1e-5,
                atol=1e-4,
            )
            result = {
                "n": len(x),
                "logit_max_error": float(abs(logits - ref[LOGITS].values).max()),
            }
            file = existing_image(root, 9412, "pgd10", name)
            if file is not None:
                values = torch.from_numpy(np.load(file, allow_pickle=False)[: len(x)])
                torch.testing.assert_close(z.cpu(), values, rtol=0, atol=0)
                result["pixel_max_error"] = float((z.cpu() - values).abs().max())
            reports[f"{tag}/{name}"] = result
            print(tag, name, result, flush=True)
            del pur
    return reports


INSTRUCTIONS = """# MSTAR 九次采样推理包

按 My_AdvPurification 分支 codex/mstar-regional-purification 的项目说明安装环境和已固定的 guided-diffusion。将整个目录解压到任意位置。代码使用项目根目录解析相对路径，也接受绝对路径。输入为 MSTAR SOC sqrt v3 的灰度张量，单通道、128×128、值域 [0,1]，不额外归一化。运行不需要攻击缓存、配对干净图、复数原片或真实标签。

```python
import torch
from advpur.research.regional.nine_bundle import load_nine, options

folder = "nine_inference"
print(options(folder))
net = load_nine(folder, path="learned", method="attention", device="cuda", bf16=True)
with torch.no_grad():
    clean, maps = net(x, return_maps=True)
    prediction = net.classifier(clean).argmax(1)
```

original 表示确定性 DDIM 更新，learned 表示学习方差试验。两者均有随机初始化，使用同一桥接 EMA，高端时刻 150。uniform 为动态均匀，attention 为动态注意力，single 为增加整图分类一致性，two 另读第二个分类器。gain 仅高通调整，protect 使用预测散射图限制结构变化，both 合用两种末端处理。options 列出可用组合。列出不代表每个方案都做过完整测试，详见仓库的验证与主复核记录。

可显式传入九个与 x 同形状的独立标准高斯场作为第二个参数。第一个用于初始噪声，后八个用于随机逆向更新。重放脚本使用种子 9412 和 109412 的两个独立随机流。示例关闭梯度用于推理。需要输入导数时开启梯度，完整采样和分类器都保留梯度。本实验只评估固定缓存，未验证整链自适应鲁棒性。
"""


def main():
    torch.set_num_threads(3)
    cfg = config()
    _, root = setup(cfg)
    dest = root / "nine_inference"
    sources, spec = write_bundle(cfg, dest)
    (dest / "使用说明.md").write_text(INSTRUCTIONS, encoding="utf8")
    files = [*spec["files"], "regional.json", "使用说明.md"]
    archive = root / "nine_inference.zip"
    temp = archive.with_suffix(".pending")
    with zipfile.ZipFile(
        temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as zf:
        for name in files:
            zf.write(dest / name, Path(dest.name) / name)
    with tempfile.TemporaryDirectory(dir=root) as tmp, zipfile.ZipFile(temp) as zf:
        if zf.testzip() is not None or len(zf.namelist()) != len(files):
            raise ValueError("Corrupted export")
        zf.extractall(tmp)
        report = replay(cfg, Path(tmp) / dest.name, sources, spec)
    temp.replace(archive)
    record(
        root / "nine_replay.json",
        {
            "sha256": file_hash(archive),
            "bytes": archive.stat().st_size,
            "manifest": file_hash(dest / "regional.json"),
            "checks": report,
        },
    )
    print(archive, file_hash(archive), flush=True)


if __name__ == "__main__":
    main()
