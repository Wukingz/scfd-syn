"""Align generated edits to original and filtered line-level labels."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.schemas.validation import LabelAlignmentResult, ValidationPass
from scfd_syn.utils.io import read_jsonl
from scfd_syn.validation.common import fail_result, pass_result


class LineMappingIndex(BaseModel):
    """Lookup from file/original line to filtered line and original labels."""

    filtered_by_file_line: dict[str, dict[int, int | None]] = Field(default_factory=dict)
    labels_by_file_line: dict[str, dict[int, int]] = Field(default_factory=dict)

    def filtered(self, file_path: str, original_line: int) -> int | None:
        return self.filtered_by_file_line.get(file_path, {}).get(original_line)

    def label(self, file_path: str, original_line: int) -> int:
        return self.labels_by_file_line.get(file_path, {}).get(original_line, 0)


def build_mapping_index(normalized_release_dir: Path) -> LineMappingIndex:
    filtered: dict[str, dict[int, int | None]] = {}
    labels: dict[str, dict[int, int]] = {}

    line_mapping = normalized_release_dir / "line_mapping.jsonl"
    if line_mapping.exists():
        for rec in read_jsonl(line_mapping):
            filtered.setdefault(rec["file_path"], {})[int(rec["original_line_number"])] = rec.get("filtered_line_number")

    files_path = normalized_release_dir / "files.jsonl"
    if files_path.exists():
        for file_rec in read_jsonl(files_path):
            file_path = file_rec["file_path"]
            labels.setdefault(file_path, {})
            for line in file_rec.get("lines", []):
                labels[file_path][int(line["original_line_number"])] = 1 if line.get("line_label") else 0

    return LineMappingIndex(filtered_by_file_line=filtered, labels_by_file_line=labels)


def align_labels(
    sample: GeneratedSample,
    template: StructuralTemplate,
    mapping: LineMappingIndex,
) -> LabelAlignmentResult:
    """Map changed lines to original/filtered line numbers and final labels."""
    if not sample.changed_lines:
        return LabelAlignmentResult(valid=False, alignment_confidence=0.0, reason="no changed lines")
    if len(sample.changed_lines) > template.constraints.max_changed_lines:
        return LabelAlignmentResult(valid=False, alignment_confidence=0.0, reason="too many changed lines for alignment")

    original_lines = [template.target_line_number + i for i in range(len(sample.changed_lines))]
    filtered_lines: list[int] = []
    labels: list[int] = []
    for original in original_lines:
        filtered = mapping.filtered(template.file_path, original)
        if filtered is None:
            return LabelAlignmentResult(
                valid=False,
                original_aligned_lines=original_lines,
                alignment_confidence=0.25,
                reason=f"original line {original} has no filtered line mapping",
            )
        filtered_lines.append(filtered)
        labels.append(1)

    local_start = _function_local_line(template)
    function_local = [local_start + i for i in range(len(original_lines))]
    return LabelAlignmentResult(
        valid=True,
        original_aligned_lines=original_lines,
        filtered_aligned_lines=filtered_lines,
        function_local_lines=function_local,
        aligned_line_labels=labels,
        alignment_confidence=1.0 if len(original_lines) == 1 else 0.85,
        reason="aligned to template target line",
    )


def validate_label_alignment(sample: GeneratedSample, template: StructuralTemplate, mapping: LineMappingIndex):
    result = align_labels(sample, template, mapping)
    if not result.valid:
        return fail_result(ValidationPass.LABEL_ALIGN, result.reason, alignment=result.model_dump(mode="json"))
    return pass_result(ValidationPass.LABEL_ALIGN, "label alignment ok", alignment=result.model_dump(mode="json"))


def _function_local_line(template: StructuralTemplate) -> int:
    target = template.target_line.strip()
    if not target:
        return 1
    for idx, line in enumerate(template.function_source.splitlines(), start=1):
        if line.strip() == target:
            return idx
    return 1
