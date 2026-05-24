"""Schemas for the feedback controller."""

from __future__ import annotations

from pydantic import BaseModel, Field

from scfd_syn.schemas.catalog import CatalogRef


class FailureCase(BaseModel):
    """A predictor failure that can drive feedback reweighting."""

    failure_id: str
    failure_type: str = Field(description="false_negative, high_confidence_false_positive, or boundary_case")
    project: str = ""
    release: str = ""
    file_path: str = ""
    line_number: int = Field(default=0, ge=0)
    family: str | None = None
    subtype: str | None = None
    structure_context: dict[str, str] = Field(default_factory=dict)
    predictor_score: float = 0.0
    true_label: int | None = None
    predicted_label: int | None = None
    reason: str = ""


class PatternMappingResult(BaseModel):
    """Mapping result from a failure case to the fixed taxonomy."""

    failure_id: str
    family: str | None = None
    subtype: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    unmapped_reason: str = ""


class GapScore(BaseModel):
    """Family/subtype demand score inferred from predictor failures."""

    key: str
    level: str = Field(description="family or subtype")
    count: int = 0
    severity_sum: float = 0.0
    score: float = 0.0


class FamilyWeight(BaseModel):
    """Per-family weight adjustment."""
    family: str
    old_weight: float
    new_weight: float
    reason: str = Field(default="")


class SubtypeWeight(BaseModel):
    """Per-subtype weight adjustment."""
    family: str
    subtype: str
    old_weight: float
    new_weight: float
    reason: str = Field(default="")


class FeedbackDirective(BaseModel):
    """Instructions produced by the feedback controller for the next round."""
    round_index: int = Field(ge=0, description="The round that WILL consume this directive")
    family_weights: list[FamilyWeight] = Field(default_factory=list)
    subtype_weights: list[SubtypeWeight] = Field(default_factory=list)
    disabled_refs: list[CatalogRef] = Field(default_factory=list, description="Entries to skip next round")
    prompt_hints: dict[str, str] = Field(default_factory=dict, description="Subtype-keyed hint overrides for prompt builder")
    budget_overrides: dict[str, int] = Field(default_factory=dict, description="Family-keyed generation budget overrides")
    arm_weight_overrides: dict[str, float] = Field(default_factory=dict, description="Pattern/edit/operator arm weights")
    notes: str = Field(default="", description="Human-readable summary of the feedback rationale")


class ArmReward(BaseModel):
    """Downstream reward for a pattern/edit/operator arm."""

    arm: str
    statement_pattern: str = ""
    site_family: str = ""
    edit_family: str = ""
    operator_id: str = ""
    acceptance_rate: float = 0.0
    validation_success_rate: float = 0.0
    delta_valid_auc: float = 0.0
    delta_pr_auc: float = 0.0
    cross_release_auc: float = 0.0
    false_positive_shift: float = 0.0
    reward_ema: float = 0.0
    current_weight: float = 1.0
    next_weight: float = 1.0


class FeedbackControllerResult(BaseModel):
    """Full feedback artifact for a completed round."""

    round_index: int = Field(ge=0)
    next_round_index: int = Field(ge=0)
    failures: list[FailureCase] = Field(default_factory=list)
    mappings: list[PatternMappingResult] = Field(default_factory=list)
    family_gap_scores: dict[str, GapScore] = Field(default_factory=dict)
    subtype_gap_scores: dict[str, GapScore] = Field(default_factory=dict)
    next_round_family_weights: dict[str, float] = Field(default_factory=dict)
    next_round_subtype_weights: dict[str, float] = Field(default_factory=dict)
    directive_bundle: FeedbackDirective
    example_pool_priority_updates: dict[str, float] = Field(default_factory=dict)
    arm_rewards: dict[str, ArmReward] = Field(default_factory=dict)
    quick_eval_status: str = "missing_or_failed"
