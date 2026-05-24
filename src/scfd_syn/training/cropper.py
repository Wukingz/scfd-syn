"""Crop accepted synthetic samples into line-level training windows."""

from __future__ import annotations

from pydantic import BaseModel, Field

from scfd_syn.schemas.training import TrainingWindowSample
from scfd_syn.schemas.validation import AcceptedSample


class WindowCropConfig(BaseModel):
    window_before: int = Field(default=5, ge=0)
    window_after: int = Field(default=5, ge=0)
    include_function_header: bool = True
    max_window_length: int = Field(default=64, ge=1)


def crop_training_window(
    accepted: AcceptedSample,
    file_record: dict,
    *,
    config: WindowCropConfig | None = None,
    finalized_index: int = 0,
) -> TrainingWindowSample:
    """Crop a target-centered window using normalized file line records."""
    cfg = config or WindowCropConfig()
    code_lines = [line for line in file_record.get("lines", []) if line.get("filtered_line_number") is not None]
    target_original = accepted.original_line_number
    target_pos = _find_target_pos(code_lines, target_original)

    start = max(0, target_pos - cfg.window_before)
    end = min(len(code_lines), target_pos + cfg.window_after + 1)

    if cfg.include_function_header:
        header_pos = _find_header_pos(code_lines, target_pos)
        if header_pos is not None:
            start = min(start, header_pos)

    if end - start > cfg.max_window_length:
        overflow = end - start - cfg.max_window_length
        trim_left = min(overflow, max(0, target_pos - start))
        start += trim_left
        overflow -= trim_left
        if overflow > 0:
            end -= overflow

    window_lines = list(code_lines[start:end])
    target_index = target_pos - start
    if 0 <= target_index < len(window_lines):
        window_lines[target_index] = dict(window_lines[target_index])
        window_lines[target_index]["source_text"] = accepted.edited_line
        window_lines[target_index]["line_label"] = True

    lines = [line.get("source_text", "") for line in window_lines]
    labels = [1 if line.get("line_label") else 0 for line in window_lines]
    original_numbers = [int(line["original_line_number"]) for line in window_lines]
    filtered_numbers = [line.get("filtered_line_number") for line in window_lines]
    release = accepted.round_index if False else file_record.get("release", "")
    project = _release_to_project(release)

    return TrainingWindowSample(
        window_id=f"win::{accepted.sample_id}",
        sample_id=accepted.sample_id,
        project=project,
        release=release,
        file_path=_synthetic_filename(accepted),
        source_file=accepted.original_file,
        lines=lines,
        labels=labels,
        code_lines=lines,
        original_line_numbers=original_numbers,
        filtered_line_numbers=filtered_numbers,
        line_labels=labels,
        target_index=max(target_index, 0),
        is_synthetic=True,
        source_sample_id=accepted.sample_id,
        family_id=accepted.catalog_ref.family,
        subtype_id=accepted.catalog_ref.subtype,
        statement_pattern=accepted.statement_pattern,
        risk_level=accepted.risk_level,
        realism_score=accepted.realism_score,
        finalized_index=finalized_index,
        lift=accepted.lift,
        discriminability=accepted.discriminability,
    )


def crop_windows(
    accepted_samples: list[AcceptedSample],
    file_records_by_path: dict[str, dict],
    *,
    config: WindowCropConfig | None = None,
) -> list[TrainingWindowSample]:
    windows: list[TrainingWindowSample] = []
    for accepted in accepted_samples:
        file_record = file_records_by_path.get(accepted.original_file)
        if file_record is None:
            continue
        windows.append(crop_training_window(accepted, file_record, config=config, finalized_index=len(windows)))
    return windows


def _find_target_pos(code_lines: list[dict], target_original: int) -> int:
    for idx, line in enumerate(code_lines):
        if int(line["original_line_number"]) == target_original:
            return idx
    raise ValueError(f"target original line {target_original} not found in normalized file")


def _find_header_pos(code_lines: list[dict], target_pos: int) -> int | None:
    for idx in range(target_pos, -1, -1):
        text = code_lines[idx].get("source_text", "").strip()
        if text.endswith("{") and "(" in text and ")" in text:
            return idx
    return None


def _release_to_project(release: str) -> str:
    return release.split("-", 1)[0] if release else ""


def _synthetic_filename(accepted: AcceptedSample) -> str:
    safe_id = accepted.sample_id.replace("::", "_").replace("/", "_").replace("\\", "_")
    return f"synthetic/{safe_id}/{accepted.original_file}"
