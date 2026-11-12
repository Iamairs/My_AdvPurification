"""Wrap a pinned third-party inference model, without claiming official EMA provenance.

Default operation only checks an existing wrapper. --write creates a new file and
never overwrites one. All paths resolve relative to the project root.
"""
from pathlib import Path
import argparse
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from advpur.common.artifacts import atomic_json, file_hash
from advpur.common.config import resolve_path
from advpur.methods.diffpure.score_model import namespace, original_score_modules


SOURCE_SHA256 = "4030d46de2576bd20ad45d52e3262bae570eafa0384ddd99baf8f5e4a514a95a"
SOURCE_COMMIT = "dc431a9d1ea6bb462824ce17ebda8e05fa445065"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="checkpoints/diffpure/pretrained/mirrors/cifar10-ddpmpp-deep-vp/diffusion_model.pt")
    parser.add_argument("--output", default="checkpoints/diffpure/pretrained/checkpoint_8.pth")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    source, output = resolve_path(args.source), resolve_path(args.output)
    if file_hash(source) != SOURCE_SHA256:
        raise ValueError("Mirror input differs from the recorded source hash")
    if args.write and output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    config_path = resolve_path("third_party/diffpure/configs/cifar10.yml")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    utils, _ = original_score_modules("pytorch_reference")
    model = utils.create_model(namespace(raw)).cpu()
    weights = torch.load(source, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if set(weights) != set(expected):
        raise ValueError("Mirror tensor keys differ from the pinned model")
    for key, tensor in weights.items():
        if key != "sigmas" and (tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype):
            raise ValueError(f"Mirror parameter mismatch: {key}")
    # scale_by_sigma=False: this generated buffer does not scale model outputs.
    # Retain the pinned model buffer for strict loading; never alter trained tensors.
    if raw["model"]["scale_by_sigma"]:
        raise ValueError("Buffer conversion requires scale_by_sigma=False")
    weights["sigmas"] = expected["sigmas"].clone()
    model.load_state_dict(weights, strict=True)
    names = [name for name, _ in model.named_parameters()]
    if args.write:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": weights,
            "ema": {"decay": raw["model"]["ema_rate"], "num_updates": 0,
                    "shadow_params": [weights[name].clone() for name in names]},
            "step": None,
        }
        with output.open("xb") as stream:
            torch.save(payload, stream)
    else:
        payload = torch.load(output, map_location="cpu", weights_only=True)
    if set(payload["model"]) != set(weights):
        raise ValueError("Wrapped model keys differ")
    for key, tensor in weights.items():
        if not torch.equal(payload["model"][key], tensor):
            raise ValueError(f"Wrapper altered source tensor: {key}")
    shadows = payload["ema"]["shadow_params"]
    if len(shadows) != len(names):
        raise ValueError("EMA parameter count differs")
    for name, shadow in zip(names, shadows):
        if not torch.equal(shadow, weights[name]):
            raise ValueError(f"EMA order/value differs from inference tensor: {name}")
    report = {
        "source": f"https://huggingface.co/fusing/cifar10-ddpmpp-deep-vp/tree/{SOURCE_COMMIT}",
        "source_sha256": SOURCE_SHA256, "wrapped_sha256": file_hash(output),
        "score_config_sha256": file_hash(config_path), "parameter_tensors": len(names),
        "all_parameter_values_and_ema_order_verified": True,
        "official_checkpoint_8_equivalence_verified": False,
        "limitations": "Inference tensors duplicated into EMA slots for loader compatibility; original EMA training state and official checkpoint identity are unverified.",
    }
    atomic_json(output.with_suffix(output.suffix + ".conversion_check.json"), report)
    if args.write:
        atomic_json(output.with_suffix(output.suffix + ".source.json"), report)
    print(report)


if __name__ == "__main__":
    main()
