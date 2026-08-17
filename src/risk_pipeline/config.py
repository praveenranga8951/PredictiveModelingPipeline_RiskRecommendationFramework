"""Configuration helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML configuration and annotate it with the repository root."""
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["_root"] = path.parent.parent
    return config


def project_path(config: dict[str, Any], configured_path: str) -> Path:
    """Resolve a configured repository-relative path."""
    return Path(config["_root"]) / configured_path
