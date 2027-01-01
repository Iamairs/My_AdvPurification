"""Purify one unmodified 128×128 linear-amplitude grayscale PNG using local frozen weights."""

import argparse
import os
from pathlib import Path
import sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))

import numpy as np
from PIL import Image
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from advpur.common.config import resolve_path
from advpur.common.evaluation.arithmetic import evaluation_arithmetic
from advpur.research.diffpure.sar_residual_design import inference, protocol


def read_image(path):
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode != "L" or im.size != (128, 128):
            raise ValueError("Expected an 8-bit, single-channel 128x128 linear PNG")
        return torch.from_numpy(np.asarray(im).copy()).float().view(1, 1, 128, 128) / 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path, absolute or relative to repository root")
    parser.add_argument("output", help="New .npy (float32) or .png (rounded 8-bit preview)")
    parser.add_argument("--trial", default=inference.PRIMARY)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=None, help="Optional single-image draw, independent of cohort")
    args = parser.parse_args()
    source, target = map(resolve_path, (args.input, args.output))
    if target == source or target.exists() or target.suffix.lower() not in (".npy", ".png"):
        raise ValueError("Select a new .npy or .png path, distinct from the input")
    x = read_image(source)
    torch.set_num_threads(3)
    device = protocol.only_device() if args.device == "cuda" else torch.device("cpu")
    rng = torch.Generator()
    seed = rng.seed() if args.seed is None else args.seed
    noise = torch.randn(x.shape, generator=rng.manual_seed(seed))
    with evaluation_arithmetic("strict_fp32"), sdpa_kernel(SDPBackend.MATH), torch.no_grad():
        net = inference.load_model(device, args.trial)
        q = net(x.to(device), noise.to(device))[0, 0].cpu().numpy()
    if not np.isfinite(q).all() or q.min() < 0 or q.max() > 1:
        raise ValueError("Invalid output")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        if target.suffix.lower() == ".png":
            Image.fromarray(np.rint(q * 255).astype("uint8")).save(stream, format="PNG")
        else:
            np.save(stream, q, allow_pickle=False)
    print("trial", args.trial, "seed", seed, "saved", target)


if __name__ == "__main__":
    main()
