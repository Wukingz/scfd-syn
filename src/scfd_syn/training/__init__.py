"""Training data integration and predictor adapter."""

from scfd_syn.training.cropper import WindowCropConfig, crop_training_window, crop_windows
from scfd_syn.training.evaluator import binary_metrics, compare_baseline_enhanced, summarize_by_group
from scfd_syn.training.exporters import export_augmented_release_csv, preprocess_code_line, window_to_reference_rows
from scfd_syn.training.predictor_adapter import PredictorAdapter, PredictorAdapterConfig, PredictorRunResult
from scfd_syn.training.runner import TrainingRunConfig, build_augmented_release, run_training

__all__ = [
    "PredictorAdapter",
    "PredictorAdapterConfig",
    "PredictorRunResult",
    "TrainingRunConfig",
    "WindowCropConfig",
    "binary_metrics",
    "build_augmented_release",
    "compare_baseline_enhanced",
    "crop_training_window",
    "crop_windows",
    "export_augmented_release_csv",
    "preprocess_code_line",
    "run_training",
    "summarize_by_group",
    "window_to_reference_rows",
]
