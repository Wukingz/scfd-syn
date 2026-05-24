"""Schemas for round and experiment orchestration."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from scfd_syn.schemas.base import StageResult
from scfd_syn.schemas.feedback import FeedbackDirective
from scfd_syn.schemas.training import PredictorResult


class RoundSummary(BaseModel):
    """Summary of a single feedback round."""
    round_index: int = Field(ge=0)
    started_at: datetime
    finished_at: datetime
    stage_results: list[StageResult] = Field(default_factory=list)
    candidates_selected: int = Field(default=0)
    samples_generated: int = Field(default=0)
    samples_accepted: int = Field(default=0)
    samples_rejected: int = Field(default=0)
    predictor_result: PredictorResult | None = None
    feedback_directive: FeedbackDirective | None = None
    notes: str = Field(default="")
