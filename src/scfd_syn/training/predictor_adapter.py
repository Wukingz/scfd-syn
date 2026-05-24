"""Adapter around the reference line-level predictor implementation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field


class PredictorAdapterConfig(BaseModel):
    reference_root: Path
    dataset_name: str
    augmented_data_dir: Path
    output_dir: Path
    python_executable: str = "python"
    train_script: str = "train_model.py"
    num_epochs: int = 20
    batch_size: int = 4
    early_stopping_patience: int = 5
    extra_args: list[str] = Field(default_factory=list)


class PredictorRunResult(BaseModel):
    command: list[str]
    return_code: int
    stdout: str = ""
    stderr: str = ""
    metrics_path: Path | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    prediction_paths: list[Path] = Field(default_factory=list)


class PredictorAdapter:
    """Subprocess wrapper; it does not modify the reference model code."""

    def __init__(
        self,
        config: PredictorAdapterConfig,
        *,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    ) -> None:
        self.config = config
        self.runner = runner

    def train(self) -> PredictorRunResult:
        cfg = self.config
        model_dir = self._model_dir
        loss_dir = self._loss_dir
        model_dir.mkdir(parents=True, exist_ok=True)
        loss_dir.mkdir(parents=True, exist_ok=True)
        cmd = self._train_command()
        proc = self.runner(cmd, cwd=str(cfg.reference_root), capture_output=True, text=True)
        metrics = collect_loss_metrics(loss_dir, cfg.dataset_name)
        metrics_path = loss_dir / f"{cfg.dataset_name}-loss_record.csv"
        return PredictorRunResult(
            command=cmd,
            return_code=int(proc.returncode),
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            metrics_path=metrics_path if metrics_path.exists() else None,
            metrics=metrics,
            prediction_paths=collect_prediction_paths(cfg.output_dir),
        )

    def evaluate(self) -> PredictorRunResult:
        # The reference script evaluates the validation release during training
        # and persists aggregate validation metrics, but not line predictions.
        metrics = collect_loss_metrics(self._loss_dir, self.config.dataset_name)
        metrics_path = self._loss_dir / f"{self.config.dataset_name}-loss_record.csv"
        return PredictorRunResult(
            command=[],
            return_code=0 if metrics else 1,
            stderr="" if metrics else "validation metrics were not found; run train() first",
            metrics_path=metrics_path if metrics_path.exists() else None,
            metrics=metrics,
            prediction_paths=collect_prediction_paths(self.config.output_dir),
        )

    @property
    def _model_dir(self) -> Path:
        return self.config.output_dir / "model"

    @property
    def _loss_dir(self) -> Path:
        return self.config.output_dir / "loss"

    def _train_command(self) -> list[str]:
        cfg = self.config
        return [
            cfg.python_executable,
            cfg.train_script,
            "-file_lvl_gt",
            str(cfg.augmented_data_dir),
            "-save_model_dir",
            str(self._model_dir) + "/",
            "-loss_dir",
            str(self._loss_dir) + "/",
            "-num_epochs",
            str(cfg.num_epochs),
            "-batch_size",
            str(cfg.batch_size),
            "-early_stopping_patience",
            str(cfg.early_stopping_patience),
            *cfg.extra_args,
        ]


def collect_loss_metrics(loss_dir: Path, dataset_name: str) -> dict[str, float]:
    path = loss_dir / f"{dataset_name}-loss_record.csv"
    if not path.exists():
        return {}
    import csv

    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    last = rows[-1]
    metrics: dict[str, float] = {}
    for key in ("valid_auc", "valid_recall_at_20_loc", "valid_effort_at_20_recall", "valid_loss", "train_loss"):
        if key in last and last[key] not in ("", None):
            try:
                metrics[key] = float(last[key])
            except ValueError:
                pass
    return metrics


def collect_prediction_paths(output_dir: Path) -> list[Path]:
    candidates = []
    for pattern in ("*prediction*.csv", "*pred*.csv", "*prediction*.jsonl", "*pred*.jsonl"):
        candidates.extend(output_dir.rglob(pattern) if output_dir.exists() else [])
    return sorted({path for path in candidates if path.is_file()})


def write_adapter_config(config: PredictorAdapterConfig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    return path
