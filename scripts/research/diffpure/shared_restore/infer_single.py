"""Run one standalone bundle on one MSTAR SOC sqrt v3 image. No training data or classifier needed."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"src"))
from advpur.common.config import resolve_path
from advpur.research.diffpure.shared_restore.single import restore_model
from advpur.research.diffpure.shared_restore.periodic_single import FORMAT, restore_periodic
from advpur.research.diffpure.shared_restore.gray_export import bounded_uint8


def read_image(path):
    if path.suffix.lower() == ".npy":
        source = np.load(path, allow_pickle=False)
        if not np.issubdtype(source.dtype, np.floating):
            raise ValueError("Expected floating-point [0,1] .npy")
        x = torch.from_numpy(source.astype(np.float32))
    else:
        with Image.open(path) as image:
            if image.mode != "L" or image.format != "PNG":
                raise ValueError("Expected an 8-bit grayscale PNG")
            x = torch.tensor(np.asarray(image), dtype=torch.float32)/255
    if tuple(x.shape) != (128, 128) or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Expected [0,1] image of shape 128 by 128")
    return x[None, None]


@torch.no_grad()
def run(args):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        raise ValueError("Expose only one physical GPU")
    record = json.loads(resolve_path(args.record).read_text(encoding="utf-8-sig"))
    loader = restore_periodic if record.get("format") == FORMAT else restore_model
    net, primary = loader(record["file"], sha256=record["sha256"], device=args.device)
    source = primary if args.source == "primary" else args.source
    x = read_image(resolve_path(args.image)).to(args.device)
    field = None if source == "self" else torch.randn(x.shape, generator=torch.Generator().manual_seed(args.seed)).to(x.device)
    output = net.predict(x, field, source=source)
    prediction = int(output.logits.argmax(1).item())
    path = resolve_path(args.out)
    path.mkdir(parents=True, exist_ok=True)
    paths = [path/n for n in ("restored.npy", "restored.png", "descriptor.npy", "summary.json")]
    if any(v.exists() for v in paths):
        raise FileExistsError("Use a new output directory")
    z = output.image[0, 0].cpu()
    change = 255*(output.image-x)
    if change.abs().max().item() > 8.001 or not torch.isfinite(output.image).all():
        raise ValueError("Invalid image estimate")
    observed = x[0, 0].cpu()
    png = bounded_uint8(observed, z)
    png_change = (png.double()-255*observed.double()).abs()
    if float(png_change.max()) > 8.0001:
        raise ValueError("Eight-bit export exceeds displacement bound")
    summary = dict(source=source, descriptor_class=net.classes[prediction],
                   class_names=net.classes, descriptor_logits=output.logits[0].tolist(),
                   field_seed=args.seed if source != "self" else None, device=args.device,
                   sha256=record["sha256"], edit_rms=float(change.square().mean().sqrt()),
                   max_gray_change=float(change.abs().max()), png_max_gray_change=float(png_change.max()),
                   png_projection_count=int((png != (z*255).round().byte()).sum()))
    np.save(paths[0], z.numpy(), allow_pickle=False)
    Image.fromarray(png.numpy()).save(paths[1])
    np.save(paths[2], output.descriptor[0].cpu().numpy(), allow_pickle=False)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    paths[3].write_text(text+"\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("out")
    p.add_argument("--record", default="docs/research/diffpure/shared_restore/results/standalone/primary.json")
    p.add_argument("--source", choices=["primary", "self", "pair", "single"], default="primary")
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--seed", type=int, default=772)
    run(p.parse_args())
