"""Schemas for candidate location selection."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from scfd_syn.schemas.catalog import CatalogRef


class ScoreBreakdown(BaseModel):
    """Itemised score components for a single candidate."""
    structural_support: float = Field(default=0.0, description="How many catalog rules matched")
    family_weight: float = Field(default=1.0, description="Current weight of the family")
    subtype_weight: float = Field(default=1.0, description="Current weight of the subtype")
    novelty: float = Field(default=0.0, description="Bonus for under-represented subtypes")
    failure_bonus: float = Field(default=0.0, description="Reserved slot for feedback-driven bonus")
    source_diversity: float = Field(default=0.0, description="Bonus for file/function diversity")
    pattern_prior_score: float = Field(default=0.0, description="Defect-profile prior for the statement pattern")
    danger_penalty: float = Field(default=0.0, description="Penalty for disabled or risky generation patterns")
    total: float = Field(default=0.0, description="Final weighted score")


class EligibleSubtype(BaseModel):
    """One eligible subtype for a candidate location."""
    family_id: str
    family_name: str
    subtype_id: str
    subtype_name: str
    match_reasons: list[str] = Field(default_factory=list)


class CandidateLocation(BaseModel):
    """A concrete source location eligible for defect-like editing."""
    candidate_id: str = Field(description="Deterministic ID: release::file_path::line_number")
    project: str = Field(default="", description="Project name extracted from release")
    release: str = Field(default="", description="Dataset release partition")
    file_path: str = Field(description="Normalized source file path")
    original_line_number: int = Field(ge=1, description="1-based line number in original source")
    filtered_line_number: int | None = Field(default=None, description="Line number after comment/blank filtering")

    function_id: str = Field(default="", description="Enclosing function stable ID")
    function_name: str = Field(default="", description="Enclosing function identifier")
    function_source: str = Field(default="", description="Full source text of enclosing function")

    source_line: str = Field(default="", description="Raw source text of the target line")
    statement_kind: str = Field(default="", description="Statement type, e.g. expression_statement")
    node_type: str = Field(default="", description="Covering AST node type")
    parent_type: str = Field(default="", description="Parent of covering statement")
    role_in_parent: str = Field(default="", description="Role in parent node")

    eligible_families: list[str] = Field(default_factory=list, description="Matched family IDs")
    eligible_subtypes: list[EligibleSubtype] = Field(default_factory=list, description="All matched subtypes with reasons")

    primary_family_id: str = Field(default="", description="Family used for budgeting")
    primary_subtype_id: str = Field(default="", description="Subtype used for budgeting")

    statement_pattern: str = Field(default="", description="Lightweight statement pattern for profile-prior selection")
    site_family: str = Field(default="", description="SCFD-Syn v2 site family (where to generate)")
    policy_tier: str = Field(default="", description="Pattern generation policy tier")
    defect_count: int = Field(default=0, description="Profile defect count for statement_pattern")
    clean_count: int = Field(default=0, description="Profile clean count for statement_pattern")
    discriminability: float = Field(default=0.0, description="Profile discriminability for statement_pattern")
    lift: float = Field(default=1.0, description="Profile lift for statement_pattern")
    pattern_prior_score: float = Field(default=0.0, description="Profile-prior candidate score component")
    safe_call_safety: str = Field(default="", description="Safety class for argument-only call mutation")
    safe_call_has_args: bool = Field(default=False, description="Whether the call has existing arguments to mutate safely")
    safe_call_boost: float = Field(default=1.0, description="Supply boost applied to safe call candidates")

    edit_family: str = Field(default="", description="Selected edit operator family (how to generate)")
    operator_id: str = Field(default="", description="Selected compatible edit operator")
    operator_requires_ast: bool = Field(default=False, description="Whether selected operator requires AST/template context")
    operator_requires_context: bool = Field(default=False, description="Whether selected operator requires multi-line context")

    score: float = Field(default=0.0, description="Final candidate score")
    score_breakdown: ScoreBreakdown = Field(default_factory=ScoreBreakdown)

    symbol_context: list[str] = Field(default_factory=list, description="Visible identifiers in scope")
    context_before: list[str] = Field(default_factory=list, description="Preceding source lines")
    context_after: list[str] = Field(default_factory=list, description="Following source lines")

    depth: int = Field(default=0, description="AST depth from function root")
    line_label: bool = Field(default=False, description="Is this line defective in original data?")
    file_label: bool = Field(default=False, description="Is the file defective?")
