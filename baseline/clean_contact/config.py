from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping

import yaml


LARGE_STORAGE_KEYS = (
    "save_dir",
    "project_artifact_dir",
    "cache_dir",
    "pretrained_dir",
    "checkpoint_dir",
    "metrics_dir",
    "predictions_dir",
    "manifest_dir",
    "reproducibility_dir",
)


def deep_update(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, Mapping) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_profile(
    profiles: Mapping[str, Any],
    name: str,
    seen: tuple[str, ...] = (),
) -> dict[str, Any]:
    if name in seen:
        chain = " -> ".join((*seen, name))
        raise ValueError(f"Recursive profile inheritance: {chain}")
    if name not in profiles:
        available = ", ".join(sorted(str(k) for k in profiles))
        raise KeyError(f"Unknown config profile '{name}'. Available profiles: {available}")
    profile = copy.deepcopy(profiles[name] or {})
    parent = profile.pop("profile_extends", None)
    if not parent:
        return profile
    base = _resolve_profile(profiles, str(parent), (*seen, name))
    return deep_update(base, profile)


def _resolve_extends_path(config_path: Path, parent: str | os.PathLike[str]) -> Path:
    parent_path = Path(parent)
    if parent_path.is_absolute():
        return parent_path
    candidates = [
        config_path.parent / parent_path,
        config_path.parent.parent / parent_path,
        config_path.parent.parent.parent / parent_path,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def list_config_profiles(path: str | os.PathLike[str]) -> list[str]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    own_profiles = list((raw.get("profiles") or {}).keys())
    if own_profiles:
        return [str(name) for name in own_profiles]
    parent = raw.get("extends")
    if parent:
        return list_config_profiles(_resolve_extends_path(config_path, parent))
    return []


def load_config(path: str | os.PathLike[str], profile: str | None = None) -> dict[str, Any]:
    """Load YAML config with CaTree-compatible extends, extends_profile, and profiles."""
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    parent = config.get("extends")
    if parent:
        parent_path = _resolve_extends_path(config_path, parent)
        parent_profile = config.pop("extends_profile", None)
        base = load_config(parent_path, profile=str(parent_profile) if parent_profile else None)
        config = deep_update(base, config)

    profiles = config.get("profiles") or {}
    selected_profile = profile or os.environ.get("CLEAN_CONTACT_PROFILE") or config.get("default_profile")
    if profiles:
        if not selected_profile:
            available = ", ".join(sorted(str(k) for k in profiles))
            raise ValueError(
                f"Config {config_path} defines profiles but none was selected. Available: {available}"
            )
        profile_cfg = _resolve_profile(profiles, str(selected_profile))
        config = deep_update(config, profile_cfg)
        config["_profile"] = str(selected_profile)
    elif selected_profile:
        config["_profile"] = str(selected_profile)

    config.pop("profiles", None)
    config.pop("default_profile", None)
    config["_config_path"] = str(config_path)
    config["_config_dir"] = str(config_path.parent)
    return config


def assert_outside_home(path: str | os.PathLike[str], label: str) -> Path:
    """Enforce storage policy: large weights, caches, and outputs must never live under /home."""
    raw = Path(path).expanduser()
    raw_str = str(raw)
    if raw_str == "/home" or raw_str.startswith("/home/"):
        raise ValueError(
            f"Storage policy violation for '{label}': {raw} is inside /home. "
            "Model weights, feature caches, checkpoints, and outputs must live under "
            "a dedicated project outputs/ or data/ directory outside /home."
        )
    return raw


def validate_storage_paths(config: Mapping[str, Any], *, enforce_outside_home: bool = True) -> None:
    if not enforce_outside_home:
        return
    storage = config.get("storage", {}) or {}
    for key in LARGE_STORAGE_KEYS:
        val = storage.get(key)
        if val:
            assert_outside_home(val, f"storage.{key}")
    runtime = config.get("runtime_outputs", {}) or {}
    if runtime.get("log_dir"):
        assert_outside_home(runtime["log_dir"], "runtime_outputs.log_dir")
    features_cfg = config.get("features", {}) or {}
    for key in ("esm2_model_dir", "resnet50_weights_path", "torch_home_dir"):
        val = features_cfg.get(key)
        if val:
            assert_outside_home(val, f"features.{key}")


def ensure_output_dirs(config: Mapping[str, Any], *, enforce_outside_home: bool = True) -> None:
    validate_storage_paths(config, enforce_outside_home=enforce_outside_home)
    storage = config.get("storage", {}) or {}
    for key in (
        "project_artifact_dir",
        "cache_dir",
        "pretrained_dir",
        "checkpoint_dir",
        "metrics_dir",
        "predictions_dir",
        "manifest_dir",
        "reproducibility_dir",
    ):
        val = storage.get(key)
        if val:
            Path(val).mkdir(parents=True, exist_ok=True)
    runtime = config.get("runtime_outputs", {}) or {}
    if runtime.get("log_dir"):
        Path(runtime["log_dir"]).mkdir(parents=True, exist_ok=True)
