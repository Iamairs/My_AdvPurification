"""用单份配对扩散权重处理单张线性幅度 SAR 图，保留浮点结果和预览。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"src"), str(root)]
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.local_reliability import coupling as c, fidelity, protocol as p, refinement as f, sampler as s
from advpur.research.local_reliability import adaptive, consensus, moment_restore, routing, shrinkage
from advpur.research.local_reliability import texture_direction, trajectory_texture


TWO_PATH = ("local60", "local120", "contrast120", "adaptive")


def weight_for(method):
    return c.WIDE if method in ("wide120", "direct120", "path63", *TWO_PATH) else c.PAIRED


def read_input(path):
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
        if data.dtype.kind != "f":
            raise ValueError("NPY 应使用 [0,1] 浮点值")
        if data.shape in ((1, 128, 128), (1, 1, 128, 128)):
            data = data.reshape(128, 128)
    elif path.suffix.lower() == ".png":
        with Image.open(path) as im:
            if im.mode != "L":
                raise ValueError("PNG 应为 8 位单通道线性幅度图")
            data = np.asarray(im, dtype=np.float32)/255.
    else:
        raise ValueError("支持 PNG 和 NPY")
    if data.shape != (128, 128) or not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
        raise ValueError("需要 128×128 的单通道图，像素为 [0,1] 有限值")
    return torch.from_numpy(data.astype(np.float32, copy=True))[None, None]


def apply(chain, x, z, method):
    """可微推理接口。随机场由调用方提供，评估时保留梯度图。"""
    if method == "path63":
        return trajectory_texture.purify(chain, x, z, step=63, source="path", variance="terminal")
    if method in TWO_PATH:
        return routing.purify(chain, x, z, method=method)
    if method == "wide120":
        return chain(x, z, s.Plan(prior=c.WIDE, level=120, reference="positive", field="uniform"))
    if method == "direct120":
        return chain(x, z, p.settings()[1][method])
    if method in fidelity.PLANS:
        return fidelity.purify(chain, x, z, method)
    if method == "positive":
        return f.positive_only(chain, x, z)
    if method == "symmetric":
        return c.controls(chain, x, z, ["symmetric"])["symmetric"]
    if method == "end_plus":
        return f.refine(chain, x, z, method)
    if method in ("single", "double_probe", "direct20"):
        return chain(x, z, p.settings()[1][method])
    raise ValueError(method)


@torch.no_grad()
def main(args):
    torch.set_num_threads(2)
    dev = p.base.device() if args.device == "cuda" else torch.device("cpu")
    src, dest = p.resolve_path(args.input), p.resolve_path(args.output)
    x = read_input(src).to(dev)
    paths = [dest/n for n in ("purified.npy", "preview.png", "inference.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("输出已存在，请指定新的输出目录")
    config = p.base.configuration()
    prior = weight_for(args.method)
    net, process = p.base.audited(config, prior, dev)
    chain = s.Purifier(net, process).eval()
    with evaluation_arithmetic("strict_fp32") as policy, sdpa_kernel(SDPBackend.MATH):
        generator = torch.Generator(device=dev).manual_seed(args.seed)
        z = torch.randn(x.shape, device=dev, dtype=x.dtype, generator=generator)
        extra = {}
        dependencies = []
        if args.method in TWO_PATH:
            y, level = routing.purify(chain, x, z, method=args.method, return_level=True)
            extra.update(selected_level=int(level.item()), window=routing.WINDOW, steps_per_path=20,
                         paths=2, unet_calls=44 if args.method == "adaptive" else 42)
            if args.method == "adaptive":
                extra.update(diagnostic=routing.INDEX, cutoff_255=routing.CUTOFF)
            dependencies = [module.__file__ for module in
                            (adaptive, consensus, moment_restore, routing, shrinkage)]
        else:
            y = apply(chain, x, z, args.method)
            if args.method == "path63":
                extra.update(selected_level=120, window=5, steps_per_path=20, paths=2, unet_calls=42,
                             texture_step=63, texture_source="path", variance="terminal")
                dependencies = [module.__file__ for module in
                                (adaptive, consensus, moment_restore, texture_direction, trajectory_texture)]
    if not torch.isfinite(y).all() or y.min() < 0 or y.max() > 1:
        raise ValueError("净化输出非有限或越界")
    values = y[0, 0].cpu().numpy()
    dest.mkdir(exist_ok=True, parents=True)
    np.save(paths[0], values, allow_pickle=False)
    Image.fromarray(np.rint(values*255).astype(np.uint8)).save(paths[1])
    weights = p.base.read_json(p.base.REPORT)["stages"][prior]
    stats = dict(method=args.method, prior=prior, seed=args.seed, device=str(dev), batch=1,
                 input_sha256=file_hash(src), output_sha256=file_hash(paths[0]),
                 checkpoint_sha256=weights["sha256"], ema=weights["ema"], arithmetic=policy,
                 code=p.dc.code_hashes(__file__, c.__file__, f.__file__, s.__file__, fidelity.__file__, p.CONFIG, *dependencies),
                 change_rmse_255=255*float((y-x).square().mean().sqrt()), **extra)
    atomic_json(paths[2], stats)
    print(f"已输出 {paths[0]}，相对输入的变化 RMSE 为 {stats['change_rmse_255']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", default="positive",
                        choices=("positive", "wide120", "direct120", "single", "end_plus", "symmetric", "double_probe", "direct20",
                                 "path63", *TWO_PATH, *fidelity.PLANS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=101010)
    main(parser.parse_args())
