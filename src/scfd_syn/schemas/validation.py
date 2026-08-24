"""Schemas for multi-pass validation."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.project_context import BuildEvidence


class ValidationPass(str, Enum):
    """Named validation passes."""
    SYNTAX = "syntax"
    STRUCTURE = "structure"
    SEMANTIC = "semantic"
    DEDUP = "dedup"
    LABEL_ALIGN = "label_alignment"
    PLAUSIBILITY = "plausibility"
    DISTRIBUTION = "distribution"
    REALISM = "realism"


class ValidationPassResult(BaseModel):
    """Result of a single validation pass on one sample."""
    pass_name: ValidationPass
    passed: bool
    message: str = Field(default="", description="Human-readable verdict or error detail")
    details: dict[str, object] = Field(default_factory=dict)


class ValidationReport(BaseModel):
    """Aggregated validation results for one generated sample."""
    sample_id: str
    catalog_ref: CatalogRef
    statement_pattern: str = ""
    policy_tier: str = ""
    site_family: str = ""
    edit_family: str = ""
    operator_id: str = ""
    pass_results: list[ValidationPassResult] = Field(default_factory=list)
    accepted: bool = Field(default=False, description="True only if ALL passes succeeded")
    rejection_reason: str | None = Field(default=None, description="First failing pass, if any")
    failed_stage: ValidationPass | None = Field(default=None, description="First failing validation stage")
    warnings: list[str] = Field(default_factory=list, description="Non-fatal quality risks found during validation")
    risk_level: str = Field(default="low", description="Highest non-fatal risk level: low, medium, or high")
    details: dict[str, object] = Field(default_factory=dict)


class LabelAlignmentResult(BaseModel):
    """Mapping from generated changed lines back to training line labels."""
    valid: bool
    original_aligned_lines: list[int] = Field(default_factory=list)
    filtered_aligned_lines: list[int] = Field(default_factory=list)
    function_local_lines: list[int] = Field(default_factory=list)
    aligned_line_labels: list[int] = Field(default_factory=list)
    alignment_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class AcceptedSample(BaseModel):
    """A sample that passed all validation and is ready for training integration."""
    sample_id: str
    template_id: str = Field(default="", description="Source structural template identifier")
    catalog_ref: CatalogRef
    release: str = Field(default="", description="Official project release")
    original_file: str = Field(description="Source file the candidate came from")
    original_line_number: int = Field(ge=1)
    original_line: str = Field(default="", description="Exact source line before injection")
    original_line_label: int | None = Field(default=None, description="Original line-level label")
    replacement_physical_lines: int = Field(default=1, ge=1)
    filtered_line_number: int | None = Field(default=None)
    function_local_line_number: int | None = Field(default=None)
    aligned_original_lines: list[int] = Field(default_factory=list)
    aligned_filtered_lines: list[int] = Field(default_factory=list)
    aligned_line_labels: list[int] = Field(default_factory=list)
    edited_line: str = Field(description="The defect-like line to inject")
    edited_function: str = Field(description="Full function source with the edit")
    round_index: int = Field(default=0, ge=0)
    statement_pattern: str = Field(default="")
    policy_tier: str = Field(default="")
    site_family: str = Field(default="")
    defect_count: int = Field(default=0)
    discriminability: float = Field(default=0.0)
    lift: float = Field(default=1.0)
    edit_family: str = Field(default="")
    operator_id: str = Field(default="")
    validation_warnings: list[str] = Field(default_factory=list)
    risk_level: str = Field(default="low")
    realism_score: int = Field(default=0, ge=0, le=5, description="Realism score 1-5: 1=unusable, 2=suspicious, 3=mechanical, 4=realistic, 5=project-realistic. 0=not scored.")
    realism_flags: list[str] = Field(default_factory=list, description="Realism check flags explaining the score")
    build_evidence: BuildEvidence | None = Field(
        default=None,
        description="Project-context build evidence; required by formal finalization",
    )
