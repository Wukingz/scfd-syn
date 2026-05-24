"""Schemas for training data integration and predictor evaluation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TrainingWindowSample(BaseModel):
    """A training-ready sample: file sequence or line-neighborhood window."""
    window_id: str = Field(description="Unique training window ID")
    file_path: str = Field(description="Source file (possibly augmented)")
    lines: list[str] = Field(description="Ordered source lines in the window")
    labels: list[int] = Field(description="Per-line 0/1 defect labels, same length as lines")
    is_synthetic: bool = Field(default=False, description="True if this window contains a generated edit")
    source_sample_id: str | None = Field(default=None, description="AcceptedSample.sample_id if synthetic")
    release: str | None = Field(default=None, description="Dataset release partition")
    sample_id: str = Field(default="", description="Accepted synthetic sample id")
    project: str = Field(default="", description="Project inferred from release")
    source_file: str = Field(default="", description="Original source file")
    code_lines: list[str] = Field(default_factory=list, description="Alias for lines in reference exporter")
    original_line_numbers: list[int] = Field(default_factory=list)
    filtered_line_numbers: list[int | None] = Field(default_factory=list)
    line_labels: list[int] = Field(default_factory=list)
    target_index: int = Field(default=0, ge=0, description="Index of synthetic target line within the window")
    family_id: str = Field(default="")
    subtype_id: str = Field(default="")
    statement_pattern: str = Field(default="")
    risk_level: str = Field(default="low")
    realism_score: int = Field(default=0, ge=0, le=5)
    finalized_index: int = Field(default=0, ge=0)
    lift: float = Field(default=1.0, description="Defect profile lift from AcceptedSample")
    discriminability: float = Field(default=0.0, description="Defect profile discriminability from AcceptedSample")


class PredictorResult(BaseModel):
    """Evaluation metrics from the line-level defect predictor."""
    run_id: str
    round_index: int = Field(default=0, ge=0)
    dataset_split: str = Field(default="test", description="Which split was evaluated (train/val/test)")
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    auc: float | None = None
    mcc: float | None = None
    top_k_accuracy: dict[int, float] = Field(default_factory=dict, description="Top-k line-level accuracy, e.g. {5: 0.72, 10: 0.85}")
    extra_metrics: dict[str, float] = Field(default_factory=dict)
