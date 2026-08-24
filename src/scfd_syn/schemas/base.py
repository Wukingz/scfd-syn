"""Base schemas shared across all stages."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class StageName(str, Enum):
    """Enumeration of all pipeline stages."""
    DATA_NORMALIZE = "data_normalize"
    AST_CACHE = "ast_cache"
    CATALOG_LOAD = "catalog_load"
    CANDIDATE_SELECT = "candidate_select"
    TEMPLATE_BUILD = "template_build"
    GENERATION = "generation"
    VALIDATION = "validation"
    PROJECT_CONTEXT_BUILD = "project_context_build"
    FINALIZE = "finalize"
    TRAINING_BUILD = "training_build"
    FEEDBACK = "feedback"


class ProjectPaths(BaseModel):
    """Filesystem paths anchoring the entire project."""
    project_root: Path = Field(description="Root of the SCFD-Syn repository")
    raw_data_dir: Path = Field(description="Directory with original dataset CSVs")
    normalized_data_dir: Path = Field(default=Path("artifacts/normalized"), description="Standardized data output")
    ast_cache_dir: Path = Field(default=Path("artifacts/ast_cache"), description="Cached AST parse results")
    catalog_dir: Path = Field(default=Path("configs/target_types"), description="Target type hierarchy configs")
    artifacts_root: Path = Field(default=Path("artifacts"), description="Top-level artifact directory")
    reports_dir: Path = Field(default=Path("reports"), description="Evaluation and summary reports")
    configs_dir: Path = Field(default=Path("configs"), description="All YAML config files")

    def resolve(self, base: Path | None = None) -> ProjectPaths:
        """Return a copy with all relative paths resolved against *base*."""
        base = base or self.project_root
        data = {}
        for name, field_val in self:
            p = Path(field_val) if not isinstance(field_val, Path) else field_val
            data[name] = p if p.is_absolute() else base / p
        return ProjectPaths(**data)


class RunConfig(BaseModel):
    """Top-level configuration for a single experiment run."""
    run_id: str = Field(description="Unique identifier for this run")
    experiment_name: str = Field(default="default", description="Logical experiment group")
    max_rounds: int = Field(default=5, ge=1, description="Maximum feedback rounds")
    seed: int = Field(default=42, description="Global random seed")
    dry_run: bool = Field(default=False, description="If True, skip LLM calls and heavy I/O")
    paths: ProjectPaths | None = Field(default=None, description="Resolved project paths")
    extra: dict[str, Any] = Field(default_factory=dict, description="Pass-through for stage-specific overrides")


class StageResult(BaseModel):
    """Uniform result envelope returned by every pipeline stage."""
    stage: StageName
    success: bool
    started_at: datetime
    finished_at: datetime
    artifact_dir: Path | None = Field(default=None, description="Where this stage wrote its outputs")
    record_count: int = Field(default=0, description="Number of primary records produced")
    error_message: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict, description="Stage-specific summary metrics")
