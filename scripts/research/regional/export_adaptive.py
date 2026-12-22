"""Export EMA, texture weights, classifier and portable policy, then replay real inputs."""

import shutil
import zipfile
from pathlib import Path

import torch
from adaptive_protocol import read
from adaptive_screen import get_prior, setup, validation
from adaptive_select import noise, noise_stream
from study import record
from train import config
from train_texture import load_texture

from advpur.common.artifacts import file_hash
from advpur.common.config import resolve_path
from advpur.research.regional.adaptive import sample
from advpur.research.regional.bundle import load_bundle
from advpur.research.regional.policies import priorities, times


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = config()
    s, root = setup(cfg)
    lock = read(root / "selection.json")
    low = read(root / "floor" / "selection.json")
    prior = get_prior(cfg, lock["model"])
    tex, digest = load_texture(cfg, cfg["texture"]["seeds"][0])
    classifiers, views, _, ids, meta = validation(cfg)
    if (
        digest != lock["model_hashes"]["texture"]
        or meta["classifier"] != lock["classifier"]
        or s["models"][lock["model"]]["sha256"] != lock["prior"]
        or lock["gate"] != "texture"
    ):
        raise ValueError("Different resources or gate family")
    out = root / "inference"
    out.mkdir(exist_ok=True)
    torch.save(
        {k: v.cpu() for k, v in prior.model.state_dict().items()}, out / "ema.pt"
    )
    torch.save({k: v.cpu() for k, v in tex.state_dict().items()}, out / "texture.pt")
    shutil.copyfile(
        resolve_path(cfg["paths"]["base_classifier"]), out / "classifier.pt"
    )
    files = {
        name: file_hash(out / name)
        for name in ("ema.pt", "texture.pt", "classifier.pt")
    }
    protocol = {
        k: lock[k]
        for k in ("grid", "eta", "gate", "high", "classifier", "prior", "model")
    }
    protocol.update(
        format="advpur_regional_texture_v1",
        files=files,
        classes=meta["data"]["classes"],
        diffusion=cfg["diffusion"]["model"],
        tested_floors=[1, low["floor"]],
        nfe=len(lock["grid"]) - 1,
        source_texture=digest,
        training_manifest=meta["data"]["manifest_sha256"],
    )
    record(out / "policy.json", protocol)
    report = []
    x = torch.cat([views["clean"][:4], views["pgd10"][:4]]).cuda()
    for layout, floor in [
        ("uniform", 1),
        ("attention", 1),
        ("attention", low["floor"]),
    ]:
        model = load_bundle(out, device="cuda", layout=layout, floor=floor, bf16=True)
        draws = noise(x, noise_stream(9531), lock["grid"])
        z, maps = model(x, draws, return_maps=True)
        a = tex(x)[0].sigmoid()
        w = priorities(x, classifiers["target"])[layout]
        t = times(a, w, lock["high"], lock["grid"][0], floor=floor)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            source = sample(prior, x, t, lock["grid"], draws, lock["eta"])
        torch.testing.assert_close(z, source, rtol=0, atol=0)
        torch.testing.assert_close(maps["T"], t, rtol=0, atol=0)
        torch.testing.assert_close(
            model.classifier(z), classifiers["target"](source), rtol=0, atol=0
        )
        report.append(
            {
                "layout": layout,
                "floor": floor,
                "seed": 9531,
                "ids": ids[:4],
                "views": ["clean", "pgd10"],
                "max_abs": float((z - source).abs().max()),
            }
        )
    record(root / "export_check.json", report)
    (out / "使用说明.md").write_text(
        "# MSTAR 单图推理\n\n使用 My_AdvPurification 的 codex/mstar-regional-purification 分支，按仓库安装依赖和已固定版本的 guided-diffusion。无需训练或测试数据。输入 x 为 [0,1] 单通道 128×128 灰度浮点张量，按 MSTAR sqrt v3 灰度表示。\n\n"
        "```python\nimport torch\nfrom advpur.research.regional.bundle import load_bundle\n"
        "model = load_bundle('inference', device='cuda', layout='attention', floor=1, bf16=True)\n"
        "z, maps = model(x, return_maps=True)\nlogits = model.classifier(z)\n```\n\n"
        f"路径相对项目根目录，也可使用绝对路径。floor 复核了 1 和 {low['floor']}，uniform 表示不分区，fixed=True 表示固定高端时刻。可将 9 个与 x 同形的高斯场作为 draws 传入。当前 η=0，只有第一个生效。该实验只验证了固定分类器迁移。\n",
        encoding="utf8",
    )
    archive = root / "inference.zip"
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
    ) as zf:
        for name in [*files, "policy.json", "使用说明.md"]:
            zf.write(out / name, Path("inference") / name)
    with zipfile.ZipFile(archive) as zf:
        if zf.testzip() is not None:
            raise ValueError("Invalid export")
    print(archive, archive.stat().st_size, file_hash(archive), flush=True)


if __name__ == "__main__":
    main()
