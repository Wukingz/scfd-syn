"""Test config loading and merging."""

from pathlib import Path

import pytest

from scfd_syn.config.loader import load_config, load_experiment_config, merge_configs


CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class TestMergeConfigs:
    def test_simple_merge(self):
        a = {"x": 1, "y": 2}
        b = {"y": 3, "z": 4}
        merged = merge_configs(a, b)
        assert merged == {"x": 1, "y": 3, "z": 4}

    def test_nested_merge(self):
        a = {"section": {"a": 1, "b": 2}}
        b = {"section": {"b": 99, "c": 3}}
        merged = merge_configs(a, b)
        assert merged["section"] == {"a": 1, "b": 99, "c": 3}

    def test_empty(self):
        assert merge_configs() == {}

    def test_three_layers(self):
        merged = merge_configs({"a": 1}, {"b": 2}, {"a": 10, "c": 3})
        assert merged == {"a": 10, "b": 2, "c": 3}


class TestLoadConfig:
    def test_load_dataset_yaml(self):
        path = CONFIGS_DIR / "data" / "dataset.yaml"
        if not path.exists():
            pytest.skip("dataset.yaml not found")
        data = load_config(path)
        assert "dataset" in data
        assert "releases" in data["dataset"]

    def test_load_generation_yaml(self):
        path = CONFIGS_DIR / "generation" / "llm.yaml"
        if not path.exists():
            pytest.skip("llm.yaml not found")
        data = load_config(path)
        assert "generation" in data
        assert "model_name" in data["generation"]


class TestLoadExperimentConfig:
    def test_load_round_runner(self):
        if not CONFIGS_DIR.exists():
            pytest.skip("configs dir not found")
        merged = load_experiment_config(CONFIGS_DIR, "round_runner")
        assert isinstance(merged, dict)
        assert "generation" in merged or "run" in merged


