from __future__ import annotations

import copy
import os
from pathlib import Path
import re
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]


def resolve_path(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    return (path if path.is_absolute() else root / path).resolve()


def merge(base: dict, update: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def set_value(config: dict, expression: str) -> None:
    if "=" not in expression:
        raise ValueError(f"Override must be key=value: {expression}")
    key, text = expression.split("=", 1)
    parts = key.split(".")
    node = config
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set nested override: {key}")
    node[parts[-1]] = yaml.safe_load(text)


def _read(path: Path, stack: tuple[Path, ...] = ()) -> dict:
    if path in stack:
        raise ValueError(f"Config inheritance cycle: {path}")
    content = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(content, dict):
        raise ValueError(f"Expected mapping in {path}")
    bases = content.pop("extends", [])
    if isinstance(bases, str):
        bases = [bases]
    result: dict = {}
    for base in bases:
        result = merge(result, _read(resolve_path(base), (*stack, path)))
    return merge(result, content)


def _interpolate(config: dict) -> dict:
    def lookup(key: str) -> Any:
        node: Any = config
        for part in key.split("."):
            node = node[part]
        return node

    pattern = re.compile(r"\$\{([^}]+)\}")

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str):
            match = pattern.fullmatch(value)
            if match:
                return copy.deepcopy(lookup(match.group(1)))
            return pattern.sub(lambda m: str(lookup(m.group(1))), value)
        return value

    for _ in range(20):
        result = walk(config)
        if result == config:
            if "${" in yaml.safe_dump(result):
                raise ValueError("Unresolved/cyclic config interpolation")
            return result
        config = result
    raise ValueError("Config interpolation exceeded 20 passes")


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    source = resolve_path(path)
    config = _read(source)
    local = ROOT / "configs/paths.local.yaml"
    if local.is_file():
        config = merge(config, _read(local))
    for expression in overrides or []:
        set_value(config, expression)
    config = _interpolate(config)
    config["config_source"] = str(source)
    if config.get("method") not in {"shared", "diffpure", "rrpd", "sar_adp"}:
        raise ValueError("Unknown method")
    if config.get("profile") not in {"smoke", "benchmark", "paper"}:
        raise ValueError("profile must be smoke, benchmark or paper")
    if config.get("allow_untrained", False) and config["profile"] != "smoke":
        raise ValueError("Untrained models are only allowed in explicitly marked smoke runs")
    return config
