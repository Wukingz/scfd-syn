"""Data-layer schemas for raw and normalized records."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class RawFileRecord(BaseModel):
    """One row from the file-level CSV."""
    file_path: str = Field(description="Java file path as it appears in the CSV")
    bug: bool = Field(description="File-level defect label")
    src: str = Field(description="Full source code text")
    release: str = Field(description="Release name this file belongs to")


class RawDefectLineRecord(BaseModel):
    """One row from the line-level CSV (defective lines only)."""
    file_path: str = Field(description="Java file path")
    line_number: int = Field(ge=1, description="1-based line number in the original source")
    src: str = Field(description="Source text of the defective line")
    release: str = Field(description="Release name")


class LineNumberMapping(BaseModel):
    """Maps an original source line to its filtered position."""
    original_line_number: int = Field(ge=1, description="1-based line number in raw source")
    filtered_line_number: int | None = Field(
        default=None,
        description="1-based position after removing comments/blanks; None if the line was filtered out",
    )
    is_comment: bool = Field(default=False)
    is_blank: bool = Field(default=False)


class NormalizedLineRecord(BaseModel):
    """A single source line with all annotations."""
    original_line_number: int = Field(ge=1)
    filtered_line_number: int | None = Field(default=None)
    source_text: str = Field(description="Raw source text (stripped)")
    is_comment: bool = Field(default=False)
    is_blank: bool = Field(default=False)
    line_label: bool = Field(default=False, description="True if this line is defective")


class NormalizedFileRecord(BaseModel):
    """A fully annotated file with per-line metadata."""
    file_path: str
    release: str
    file_label: bool = Field(description="File-level defect label")
    is_test_file: bool = Field(default=False)
    total_lines: int = Field(ge=0)
    code_lines: int = Field(ge=0, description="Lines after filtering comments/blanks")
    defect_line_count: int = Field(ge=0)
    lines: list[NormalizedLineRecord] = Field(default_factory=list)
    line_number_map: list[LineNumberMapping] = Field(default_factory=list)


class ReleaseStats(BaseModel):
    """Summary statistics for a single release."""
    release: str
    project: str
    total_files: int = 0
    java_files: int = 0
    buggy_files: int = 0
    clean_files: int = 0
    test_files: int = 0
    total_lines: int = 0
    code_lines: int = 0
    defect_lines: int = 0


class ReleaseDatasetManifest(BaseModel):
    """Top-level manifest listing all releases and their stats."""
    data_root: str
    releases: list[ReleaseStats] = Field(default_factory=list)
    total_releases: int = 0
    total_files: int = 0
    total_defect_lines: int = 0
