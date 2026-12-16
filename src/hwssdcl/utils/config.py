"""YAML configuration loader with simple `extends:` inheritance.

Configs live under ``configs/`` and inherit from one another via an ``extends:``
key naming a path relative to the current file. Child keys override parents,
and nested mappings are merged recursively.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

__all__ = ["load_config", "merge", "resolve_path"]


def _deep_merge(base: dict, override: Mapping[str, Any]) -> dict:
    """Recursive dict merge. Lists are REPLACED (not concatenated)."""
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, Mapping):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def merge(*cfgs: Mapping[str, Any]) -> dict:
    """Merge configuration dictionaries in order (later overrides earlier)."""
    result: dict = {}
    for cfg in cfgs:
        result = _deep_merge(result, cfg)
    return result


def resolve_path(root: str | Path, path: str | Path) -> Path:
    """Resolve ``path`` relative to the directory of ``root``."""
    root = Path(root)
    base = root.parent if root.is_file() else root
    return (base / path).resolve()


def load_config(path: str | Path) -> dict:
    """Load a YAML config, resolving ``extends:`` chains relative to the file."""
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    parent_rel = cfg.pop("extends", None)
    if parent_rel is None:
        return cfg

    parent_path = resolve_path(path, parent_rel)
    parent = load_config(parent_path)
    return _deep_merge(parent, cfg)
