"""Schemas for project-context build and optional test evidence."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class BuildStatus(str, Enum):
    """Final status of a baseline-normalized mutant build."""

    BUILD_PASS = "BUILD_PASS"
    MUTANT_COMPILE_FAIL = "MUTANT_COMPILE_FAIL"
    BASELINE_UNQUALIFIED = "BASELINE_UNQUALIFIED"
    SOURCE_MISMATCH = "SOURCE_MISMATCH"
    INFRA_ERROR = "INFRA_ERROR"
    TIMEOUT = "TIMEOUT"


class TestStatus(str, Enum):
    """Optional behavioral evidence; never an acceptance gate."""

    BASELINE_AND_MUTANT_PASS = "BASELINE_AND_MUTANT_PASS"
    BASELINE_PASS_MUTANT_NEW_FAILURE = "BASELINE_PASS_MUTANT_NEW_FAILURE"
    BASELINE_FAIL_NO_NEW_FAILURE = "BASELINE_FAIL_NO_NEW_FAILURE"
    TEST_INFRA_ERROR = "TEST_INFRA_ERROR"
    TEST_TIMEOUT = "TEST_TIMEOUT"
    NOT_RUN = "NOT_RUN"


class BuildMetadataReplacement(BaseModel):
    """An explicitly count-checked build-file compatibility replacement."""

    file: str
    old: str
    new: str
    expected_count: int = Field(default=1, ge=1)

    @field_validator("file")
    @classmethod
    def validate_relative_file(cls, value: str) -> str:
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("metadata replacement file must be a safe relative path")
        return value


class ProjectBuildProfile(BaseModel):
    """Reproducible build profile for one official project release."""

    project: str
    release: str
    source_root: Path
    source_fingerprint: str
    compile_command: list[str]
    test_compile_command: list[str] | None = None
    test_command: list[str] | None = None
    environment: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=600, ge=1)
    workers: int = Field(default=1, ge=1)
    build_metadata_replacements: list[BuildMetadataReplacement] = Field(default_factory=list)
    excluded_source_prefixes: list[str] = Field(default_factory=list)
    require_clean_target: bool = True
    exclude_test_files: bool = True
    max_nonempty_line: int = Field(default=1200, ge=1)
    max_replacement_physical_lines: int = Field(default=1, ge=1)
    max_samples_per_file: int = Field(default=1, ge=1)
    test_file_markers: list[str] = Field(
        default_factory=lambda: ["/src/test/", "\\src\\test\\", "/test/", "\\test\\"]
    )

    @field_validator("compile_command", "test_compile_command", "test_command")
    @classmethod
    def validate_argv(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        if not value or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("build commands must be non-empty YAML string arrays")
        return value

    @field_validator("excluded_source_prefixes")
    @classmethod
    def validate_excluded_prefixes(cls, values: list[str]) -> list[str]:
        for value in values:
            path = Path(value)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("excluded source prefixes must be safe relative paths")
        return values

    @model_validator(mode="after")
    def validate_identity(self) -> "ProjectBuildProfile":
        if not self.project.strip() or not self.release.strip():
            raise ValueError("project and release are required")
        if not self.source_fingerprint.strip():
            raise ValueError("source_fingerprint is required")
        return self


class BuildEvidence(BaseModel):
    """Compact immutable evidence embedded in a finalized sample."""

    status: BuildStatus
    project: str
    release: str
    profile_hash: str
    source_fingerprint: str
    baseline_cache_key: str
    mutant_cache_key: str
    command_hash: str
    source_hash: str
    original_line_hash: str
    edited_line_hash: str
    result_path: str = ""
    test_status: TestStatus = TestStatus.NOT_RUN
    imported: bool = False


class ProjectContextBuildResult(BaseModel):
    """Auditable result for one candidate edit in its project context."""

    sample_id: str
    project: str
    release: str
    filename: str
    line_number: int = Field(ge=1)
    status: BuildStatus
    baseline_status: str
    mutant_status: str
    compile_mode: str = "compile"
    command: list[str]
    baseline_exit_code: int | None = None
    mutant_exit_code: int | None = None
    baseline_duration_seconds: float = Field(default=0.0, ge=0.0)
    mutant_duration_seconds: float = Field(default=0.0, ge=0.0)
    baseline_log: str = ""
    mutant_log: str = ""
    profile_hash: str
    source_fingerprint: str
    source_hash: str
    command_hash: str
    original_line_hash: str
    edited_line_hash: str
    baseline_cache_key: str
    mutant_cache_key: str
    used_test_compile: bool = False
    test_status: TestStatus = TestStatus.NOT_RUN
    test_details: dict[str, Any] = Field(default_factory=dict)
    imported: bool = False
    message: str = ""

    def evidence(self, *, result_path: str = "") -> BuildEvidence:
        return BuildEvidence(
            status=self.status,
            project=self.project,
            release=self.release,
            profile_hash=self.profile_hash,
            source_fingerprint=self.source_fingerprint,
            baseline_cache_key=self.baseline_cache_key,
            mutant_cache_key=self.mutant_cache_key,
            command_hash=self.command_hash,
            source_hash=self.source_hash,
            original_line_hash=self.original_line_hash,
            edited_line_hash=self.edited_line_hash,
            result_path=result_path,
            test_status=self.test_status,
            imported=self.imported,
        )
