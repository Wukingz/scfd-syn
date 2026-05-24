"""YAML configuration loader with layered merge support."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scfd_syn.utils.io import read_yaml


def load_config(path: Path) -> dict[str, Any]:
    """Load a single YAML file and return as dict."""
    return read_yaml(path) or {}


def merge_configs(*layers: dict[str, Any]) -> dict[str, Any]:
    """Shallow-merge multiple config dicts (later layers override earlier ones)."""
    merged: dict[str, Any] = {}
    for layer in layers:
        for key, value in layer.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged


def load_experiment_config(configs_dir: Path, experiment_name: str = "round_runner") -> dict[str, Any]:
    """Load and merge all config layers for an experiment.

    Merge order (later overrides earlier):
      1. configs/data/dataset.yaml
      2. configs/target_types/catalog.yaml
      3. configs/candidate/selection.yaml
      4. configs/template/extraction.yaml
      5. configs/generation/llm.yaml
      6. configs/validation/rules.yaml
      7. configs/training/integration.yaml
      8. configs/feedback/controller.yaml
      9. configs/experiment/{experiment_name}.yaml
    """
    layer_paths = [
        configs_dir / "data" / "dataset.yaml",
        configs_dir / "target_types" / "catalog.yaml",
        configs_dir / "candidate" / "selection.yaml",
        configs_dir / "template" / "extraction.yaml",
        configs_dir / "generation" / "llm.yaml",
        configs_dir / "validation" / "rules.yaml",
        configs_dir / "training" / "integration.yaml",
        configs_dir / "feedback" / "controller.yaml",
        configs_dir / "experiment" / f"{experiment_name}.yaml",
    ]
    layers: list[dict[str, Any]] = []
    for p in layer_paths:
        if p.exists():
            layers.append(load_config(p))
    return merge_configs(*layers)
