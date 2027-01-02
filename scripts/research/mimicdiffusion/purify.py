"""Single image inference with MimicDiffusion. No attack inputs, labels or classifiers required."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

import numpy as np
from PIL import Image
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.mimicdiffusion import inference, resources as r


def read(path, dataset):
    mode, side = ("L", 128) if dataset == "mstar" else ("RGB", 32)
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
        if data.dtype != np.float32:
            raise ValueError("Expected an FP32 image in [0,1]")
    else:
        with Image.open(path) as im:
            if im.format != "PNG" or im.mode != mode or im.size != (side, side):
                raise ValueError(f"Expected a native {side}x{side} {mode} PNG")
            data = np.asarray(im, dtype=np.float32)/255
    expected = (side, side) if mode == "L" else (side, side, 3)
    if data.shape != expected or not np.isfinite(data).all() or data.min() < 0 or data.max() > 1:
        raise ValueError(f"Expected {expected} and values in [0,1]")
    x = torch.from_numpy(data.copy())
    return (x[None, None] if mode == "L" else x.permute(2,0,1)[None]).contiguous()


def save(path, batch):
    array = batch.detach().cpu()[0].permute(1,2,0).contiguous().numpy()
    if array.shape[-1] == 1:
        array = array[...,0]
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError("Invalid result")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        if path.suffix.lower() == ".png":
            Image.fromarray(np.rint(array*255).astype("uint8")).save(stream, format="PNG")
        else:
            np.save(stream, array, allow_pickle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=r.DATASETS)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--method", default="public")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, help="Optional reproducible stream for this one image")
    args = p.parse_args()
    source, target = map(resolve_path, (args.input, args.output))
    if target.suffix.lower() not in (".npy", ".png") or target.exists() or source == target:
        p.error("Choose an unused output path ending in .npy or .png")
    x = read(source, args.dataset)
    torch.set_num_threads(4)
    device = r.rgb.only_device() if args.device == "cuda" else torch.device("cpu")
    seed = torch.Generator().seed() if args.seed is None else args.seed
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH), torch.no_grad():
        model = inference.model(args.dataset, args.method, device)
        save(target, model(x.to(device), seed=seed))
    print(args.dataset, args.method, seed, target)


if __name__ == "__main__":
    main()
