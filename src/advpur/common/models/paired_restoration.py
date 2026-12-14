"""Construction and checkpoint contract for SGID and DiLCA."""
import torch

from ..artifacts import file_hash
from ..config import resolve_path


METHODS = frozenset({"sgid", "dilca"})
FORMAT = "advpur_paired_restoration_v1"


def build_restorer(config, device):
    method = config["method"]
    if method == "sgid":
        from ...methods.sgid.model import SGID
        return SGID(config[method], config["purification"]).to(device)
    if method == "dilca":
        from ...methods.dilca.model import DiLCA
        return DiLCA(config[method], config["purification"]).to(device)
    raise ValueError(f"Unknown paired restorer: {method}")


def load_restorer(config, device, dataset_info=None, *, trainable=False):
    checkpoint = config["diffusion"].get("checkpoint")
    model = build_restorer(config, device)
    info = {"path": None, "sha256": None, "untrained": not checkpoint,
            "sampler": config["purification"]["sampler"]}
    if not checkpoint:
        if not trainable and not config.get("allow_untrained", False):
            raise FileNotFoundError("diffusion.checkpoint is required for paired restoration evaluation")
        return model.eval().requires_grad_(trainable), info
    path = resolve_path(checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    method = config["method"]
    if (payload.get("format"), payload.get("method"), payload.get("model_config")) != (
            FORMAT, method, config[method]):
        raise ValueError("Paired restoration checkpoint belongs to another method or model configuration")
    if config["profile"] != "smoke" and payload.get("profile") == "smoke":
        raise ValueError("Smoke checkpoint cannot be used for formal evaluation")
    expected = (dataset_info or {}).get("manifest_sha256") or config.get("resources", {}).get("manifest_sha256")
    if expected and payload["data_train"]["manifest_sha256"] != expected:
        raise ValueError("Checkpoint was trained on another MSTAR conversion manifest")
    use_ema = config["diffusion"].get("use_ema", True)
    model.load_state_dict(payload["ema_state_dict" if use_ema else "state_dict"], strict=True)
    info.update(path=str(path), sha256=file_hash(path), source_method=method, source_run=payload["run_id"],
                profile=payload["profile"], step=payload["step"], use_ema=use_ema)
    return model.eval().requires_grad_(trainable), info
