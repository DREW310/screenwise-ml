"""Load project settings from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML file and check settings shared by the commands."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    fractions = [
        config["data"]["train_fraction"],
        config["data"]["validation_fraction"],
        config["data"]["test_fraction"],
    ]
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("Train, validation, and test fractions must sum to 1.0.")

    capacity = config["decision"]["screening_capacity"]
    if not 0 < capacity <= 1:
        raise ValueError("Screening capacity must be in the interval (0, 1].")

    return config
