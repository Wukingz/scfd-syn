"""Source-aware placement of accepted synthetic samples into training CSVs."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from scfd_syn.schemas.training import TrainingWindowSample
from scfd_syn.training.exporters import (
    REFERENCE_COLUMNS,
    _stratified_subsample,
    append_synthetic_files,
    apply_inplace_injections,
    full_file_synthetic_rows,
    preprocess_code_line,
    target_edited_line,
    target_original_line_number,
    write_reference_csv,
)
from scfd_syn.utils.io import write_json


PlacementMode = Literal["add_only", "inplace_only", "hybrid", "paired_hybrid"]


class PlacementConfig(BaseModel):
    """Configuration for source-aware sample placement."""

    mode: PlacementMode = "add_only"
    inplace_target: int | None = Field(default=None, ge=0)
    add_target: int | None = Field(default=None, ge=0)
    max_inplace_per_file: int = Field(default=1, ge=0)
    max_add_per_file: int = Field(default=1, ge=0)
    min_realism_score: int = Field(default=4, ge=0, le=5)
    max_risk: str | None = "low"
    require_effective_change: bool = True
    require_inplace_clean_line: bool = True


@dataclass(frozen=True)
class PlacementCandidate:
    window: TrainingWindowSample
    baseline_code_line: str
    baseline_line_label: str
    baseline_file_label: str
    synthetic_code_line: str
    synthetic_file_rows: int


@dataclass
class PlacementResult:
    csv_path: Path
    inplace_windows: list[TrainingWindowSample]
    add_windows: list[TrainingWindowSample]
    skipped: list[dict]
    summary: dict


def build_placed_release_csv(
    windows: list[TrainingWindowSample],
    baseline_rows: list[dict],
    output_csv: Path,
    output_dir: Path,
    *,
    config: PlacementConfig | None = None,
) -> PlacementResult:
    """Build a training CSV using add-only, in-place, hybrid, or paired-hybrid placement."""
    cfg = config or PlacementConfig()
    if cfg.mode == "add_only":
        return _build_add_only(windows, baseline_rows, output_csv, output_dir, cfg)

    baseline_lookup = _build_baseline_lookup(baseline_rows)
    target_distribution = Counter(_pattern(window) for window in windows)
    candidates: list[PlacementCandidate] = []
    skipped: list[dict] = []

    for idx, window in enumerate(windows):
        candidate, reason = _make_candidate(idx, window, baseline_rows, baseline_lookup, cfg)
        if candidate is None:
            skipped.append(_skip_record(idx, window, reason, "candidate"))
        else:
            candidates.append(candidate)

    inplace_candidates: list[PlacementCandidate] = []
    for idx, candidate in enumerate(candidates):
        if cfg.require_inplace_clean_line and str(candidate.baseline_line_label) != "0":
            skipped.append(_candidate_skip_record(candidate, "baseline_line_not_clean_for_inplace", "inplace"))
            continue
        inplace_candidates.append(candidate)

    inplace_selected, inplace_skipped = _select_by_file_quota(
        inplace_candidates,
        target_distribution,
        cfg.inplace_target,
        cfg.max_inplace_per_file,
        "inplace",
    )
    skipped.extend(inplace_skipped)

    selected_ids = {c.window.sample_id for c in inplace_selected}
    if cfg.mode == "inplace_only":
        add_selected: list[PlacementCandidate] = []
    else:
        add_candidates = [c for c in candidates if c.window.sample_id not in selected_ids]
        add_selected, add_skipped = _select_add_candidates(
            add_candidates,
            inplace_selected,
            target_distribution,
            cfg,
        )
        skipped.extend(add_skipped)

    output_rows = apply_inplace_injections(
        baseline_rows,
        [c.window for c in inplace_selected],
        require_clean_line=cfg.require_inplace_clean_line,
    )
    output_rows = append_synthetic_files(output_rows, [c.window for c in add_selected], baseline_rows)
    write_reference_csv(output_rows, output_csv)

    summary = _summary(cfg, windows, baseline_rows, output_rows, candidates, inplace_selected, add_selected, skipped)
    write_json(output_dir / "placement_summary.json", summary)
    _write_manifest(output_dir / "placement_manifest.csv", inplace_selected, add_selected)
    _write_skipped(output_dir / "skipped_placement_samples.csv", skipped)

    return PlacementResult(
        csv_path=output_csv,
        inplace_windows=[c.window for c in inplace_selected],
        add_windows=[c.window for c in add_selected],
        skipped=skipped,
        summary=summary,
    )


def write_add_only_placement_artifacts(
    windows: list[TrainingWindowSample],
    baseline_rows: list[dict],
    output_dir: Path,
    *,
    selected_count: int | None = None,
) -> dict:
    """Write lightweight placement artifacts for the legacy add-only exporter."""
    selected_windows = (
        _stratified_subsample(windows, selected_count)
        if selected_count is not None and selected_count < len(windows)
        else list(windows)
    )
    selected = [
        PlacementCandidate(
            window=window,
            baseline_code_line="",
            baseline_line_label="",
            baseline_file_label="",
            synthetic_code_line=preprocess_code_line(target_edited_line(window)),
            synthetic_file_rows=len(full_file_synthetic_rows(window, baseline_rows)),
        )
        for window in selected_windows
    ]
    summary = {
        "placement_mode": "add_only",
        "input_windows": len(windows),
        "add_samples": len(selected),
        "inplace_samples": 0,
        "discard_records": max(0, len(windows) - len(selected)),
        "target_pattern_distribution": dict(Counter(_pattern(window) for window in windows)),
        "add_pattern_distribution": dict(Counter(_pattern(candidate.window) for candidate in selected)),
        "compatibility_note": "add_only uses the legacy full-file synthetic exporter",
    }
    write_json(output_dir / "placement_summary.json", summary)
    _write_manifest(output_dir / "placement_manifest.csv", [], selected)
    skipped = [
        _skip_record(i, window, "max_synthetic_files_limit", "add")
        for i, window in enumerate(windows)
        if window not in selected_windows
    ]
    _write_skipped(output_dir / "skipped_placement_samples.csv", skipped)
    return summary


def _build_add_only(
    windows: list[TrainingWindowSample],
    baseline_rows: list[dict],
    output_csv: Path,
    output_dir: Path,
    cfg: PlacementConfig,
) -> PlacementResult:
    rows = append_synthetic_files(baseline_rows, windows, baseline_rows)
    write_reference_csv(rows, output_csv)
    selected = [
        PlacementCandidate(
            window=window,
            baseline_code_line="",
            baseline_line_label="",
            baseline_file_label="",
            synthetic_code_line=preprocess_code_line(target_edited_line(window)),
            synthetic_file_rows=len(full_file_synthetic_rows(window, baseline_rows)),
        )
        for window in windows
    ]
    summary = _summary(cfg, windows, baseline_rows, rows, selected, [], selected, [])
    write_json(output_dir / "placement_summary.json", summary)
    _write_manifest(output_dir / "placement_manifest.csv", [], selected)
    _write_skipped(output_dir / "skipped_placement_samples.csv", [])
    return PlacementResult(output_csv, [], windows, [], summary)


def _make_candidate(
    finalized_index: int,
    window: TrainingWindowSample,
    baseline_rows: list[dict],
    baseline_lookup: dict[tuple[str, int], dict],
    cfg: PlacementConfig,
) -> tuple[PlacementCandidate | None, str]:
    if cfg.max_risk and _risk_value(_risk(window)) > _risk_value(cfg.max_risk):
        return None, f"risk_level:{_risk(window)}"
    if _realism_score(window) < cfg.min_realism_score:
        return None, f"realism_score:{_realism_score(window)}"

    try:
        target_line = target_original_line_number(window)
        synthetic_code_line = preprocess_code_line(target_edited_line(window))
    except ValueError as exc:
        return None, str(exc)

    key = (window.source_file, target_line)
    baseline_row = baseline_lookup.get(key)
    if baseline_row is None:
        return None, "baseline_line_not_found"
    if not synthetic_code_line.strip():
        return None, "synthetic_code_line_empty"
    if cfg.require_effective_change and synthetic_code_line == str(baseline_row["code_line"]):
        return None, "no_effective_code_change"

    return PlacementCandidate(
        window=window,
        baseline_code_line=str(baseline_row["code_line"]),
        baseline_line_label=str(baseline_row["line-label"]),
        baseline_file_label=str(baseline_row["file-label"]),
        synthetic_code_line=synthetic_code_line,
        synthetic_file_rows=len(full_file_synthetic_rows(window, baseline_rows)),
    ), ""


def _build_baseline_lookup(baseline_rows: list[dict]) -> dict[tuple[str, int], dict]:
    lookup: dict[tuple[str, int], dict] = {}
    for row in baseline_rows:
        key = (str(row["filename"]), int(row["line_number"]))
        if key in lookup:
            raise ValueError(f"Duplicate baseline filename/line_number key: {key}")
        lookup[key] = row
    return lookup


def _select_by_file_quota(
    candidates: list[PlacementCandidate],
    target_distribution: Counter[str],
    target_count: int | None,
    max_per_file: int,
    stage: str,
) -> tuple[list[PlacementCandidate], list[dict]]:
    if max_per_file <= 0:
        return [], [_candidate_skip_record(c, f"{stage}_per_file_limit_zero", stage) for c in candidates]

    by_file: dict[str, list[PlacementCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_file[candidate.window.source_file].append(candidate)

    selected: list[PlacementCandidate] = []
    skipped: list[dict] = []
    selected_distribution: Counter[str] = Counter()
    for filename in sorted(by_file, key=lambda f: min(_finalized_index(c.window) for c in by_file[f])):
        group = sorted(by_file[filename], key=lambda c: _finalized_index(c.window))
        winners: list[PlacementCandidate] = []
        remaining = list(group)
        while remaining and len(winners) < max_per_file:
            winner = _choose_quota_preserving(remaining, selected_distribution, target_distribution)
            winners.append(winner)
            selected_distribution[_pattern(winner.window)] += 1
            remaining = [c for c in remaining if c is not winner]
        selected.extend(winners)
        for candidate in remaining:
            skipped.append(_candidate_skip_record(candidate, "per_file_limit", stage))

    selected = _trim_to_target(selected, target_distribution, target_count)
    selected_ids = {c.window.sample_id for c in selected}
    for candidate in candidates:
        if candidate.window.sample_id not in selected_ids and not any(
            row.get("sample_id") == candidate.window.sample_id and row.get("stage") == stage for row in skipped
        ):
            skipped.append(_candidate_skip_record(candidate, f"{stage}_target_limit", stage))

    selected.sort(key=lambda c: _finalized_index(c.window))
    return selected, skipped


def _select_add_candidates(
    candidates: list[PlacementCandidate],
    inplace_selected: list[PlacementCandidate],
    target_distribution: Counter[str],
    cfg: PlacementConfig,
) -> tuple[list[PlacementCandidate], list[dict]]:
    if cfg.max_add_per_file <= 0:
        return [], [_candidate_skip_record(c, "add_per_file_limit_zero", "add") for c in candidates]

    inplace_files = {c.window.source_file for c in inplace_selected}
    by_file: dict[str, list[PlacementCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_file[candidate.window.source_file].append(candidate)

    selected: list[PlacementCandidate] = []
    skipped: list[dict] = []
    selected_distribution: Counter[str] = Counter()
    if cfg.mode == "paired_hybrid":
        file_order = sorted(by_file, key=lambda f: (f not in inplace_files, min(_finalized_index(c.window) for c in by_file[f])))
    else:
        file_order = sorted(by_file, key=lambda f: min(_finalized_index(c.window) for c in by_file[f]))

    for filename in file_order:
        group = sorted(by_file[filename], key=lambda c: _finalized_index(c.window))
        winners: list[PlacementCandidate] = []
        remaining = list(group)
        while remaining and len(winners) < cfg.max_add_per_file:
            winner = _choose_quota_preserving(remaining, selected_distribution, target_distribution)
            winners.append(winner)
            selected_distribution[_pattern(winner.window)] += 1
            remaining = [c for c in remaining if c is not winner]
        selected.extend(winners)
        for candidate in remaining:
            skipped.append(_candidate_skip_record(candidate, "add_per_file_limit", "add"))

    selected = _trim_to_target(selected, target_distribution, cfg.add_target)
    selected_ids = {c.window.sample_id for c in selected}
    for candidate in candidates:
        if candidate.window.sample_id not in selected_ids and not any(
            row.get("sample_id") == candidate.window.sample_id and row.get("stage") == "add" for row in skipped
        ):
            skipped.append(_candidate_skip_record(candidate, "add_target_limit", "add"))
    selected.sort(key=lambda c: _finalized_index(c.window))
    return selected, skipped


def _trim_to_target(
    candidates: list[PlacementCandidate],
    target_distribution: Counter[str],
    target_count: int | None,
) -> list[PlacementCandidate]:
    if target_count is None or len(candidates) <= target_count:
        return candidates
    if target_count <= 0:
        return []
    selected: list[PlacementCandidate] = []
    selected_distribution: Counter[str] = Counter()
    remaining = sorted(candidates, key=lambda c: _finalized_index(c.window))
    while remaining and len(selected) < target_count:
        winner = _choose_quota_preserving(remaining, selected_distribution, target_distribution)
        selected.append(winner)
        selected_distribution[_pattern(winner.window)] += 1
        remaining = [c for c in remaining if c is not winner]
    return selected


def _choose_quota_preserving(
    candidates: list[PlacementCandidate],
    selected_distribution: Counter[str],
    target_distribution: Counter[str],
) -> PlacementCandidate:
    def score(candidate: PlacementCandidate) -> tuple[float, int, int]:
        target = max(target_distribution.get(_pattern(candidate.window), 1), 1)
        fill_ratio = selected_distribution.get(_pattern(candidate.window), 0) / float(target)
        return (fill_ratio, -_realism_score(candidate.window), _finalized_index(candidate.window))

    return min(candidates, key=score)


def _write_manifest(path: Path, inplace_selected: list[PlacementCandidate], add_selected: list[PlacementCandidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "pool", "sample_id", "source_file", "target_line", "statement_pattern",
        "risk_level", "realism_score", "synthetic_filename", "synthetic_file_rows",
        "baseline_code_line", "synthetic_code_line", "old_line_label", "new_line_label",
        "old_file_label", "new_file_label",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for pool, candidates in [("inplace", inplace_selected), ("add", add_selected)]:
            for candidate in candidates:
                writer.writerow(_manifest_record(pool, candidate))


def _write_skipped(path: Path, skipped: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["stage", "sample_id", "source_file", "target_line", "statement_pattern", "risk_level", "realism_score", "skip_reason"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in skipped:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _summary(
    cfg: PlacementConfig,
    windows: list[TrainingWindowSample],
    baseline_rows: list[dict],
    output_rows: list[dict],
    candidates: list[PlacementCandidate],
    inplace_selected: list[PlacementCandidate],
    add_selected: list[PlacementCandidate],
    skipped: list[dict],
) -> dict:
    return {
        "placement_mode": cfg.mode,
        "config": cfg.model_dump(mode="json"),
        "baseline_rows": len(baseline_rows),
        "output_rows": len(output_rows),
        "appended_rows": max(0, len(output_rows) - len(baseline_rows)),
        "synthetic_rows": sum(1 for row in output_rows if str(row.get("filename", "")).startswith("synthetic/")),
        "input_windows": len(windows),
        "eligible_candidates": len(candidates),
        "inplace_samples": len(inplace_selected),
        "add_samples": len(add_selected),
        "discard_records": len(skipped),
        "inplace_files": len({c.window.source_file for c in inplace_selected}),
        "add_files": len({c.window.source_file for c in add_selected}),
        "overlap_source_files": len({c.window.source_file for c in inplace_selected} & {c.window.source_file for c in add_selected}),
        "label_values": {
            "file-label": dict(Counter(str(row.get("file-label", "")) for row in output_rows)),
            "line-label": dict(Counter(str(row.get("line-label", "")) for row in output_rows)),
        },
        "target_pattern_distribution": dict(Counter(_pattern(window) for window in windows)),
        "inplace_pattern_distribution": dict(Counter(_pattern(c.window) for c in inplace_selected)),
        "add_pattern_distribution": dict(Counter(_pattern(c.window) for c in add_selected)),
        "skip_reasons": dict(Counter(str(row.get("skip_reason", "")) for row in skipped)),
    }


def _manifest_record(pool: str, candidate: PlacementCandidate) -> dict:
    return {
        "pool": pool,
        "sample_id": candidate.window.sample_id,
        "source_file": candidate.window.source_file,
        "target_line": target_original_line_number(candidate.window),
        "statement_pattern": _pattern(candidate.window),
        "risk_level": _risk(candidate.window),
        "realism_score": _realism_score(candidate.window),
        "synthetic_filename": candidate.window.file_path,
        "synthetic_file_rows": candidate.synthetic_file_rows,
        "baseline_code_line": candidate.baseline_code_line,
        "synthetic_code_line": candidate.synthetic_code_line,
        "old_line_label": candidate.baseline_line_label,
        "new_line_label": 1,
        "old_file_label": candidate.baseline_file_label,
        "new_file_label": 1,
    }


def _skip_record(index: int, window: TrainingWindowSample, reason: str, stage: str) -> dict:
    return {
        "stage": stage,
        "sample_id": window.sample_id,
        "source_file": window.source_file,
        "target_line": _safe_target_line(window),
        "statement_pattern": _pattern(window),
        "risk_level": _risk(window),
        "realism_score": _realism_score(window),
        "skip_reason": reason,
    }


def _candidate_skip_record(candidate: PlacementCandidate, reason: str, stage: str) -> dict:
    return _skip_record(_finalized_index(candidate.window), candidate.window, reason, stage)


def _pattern(window: TrainingWindowSample) -> str:
    return getattr(window, "statement_pattern", "") or window.subtype_id or "unknown"


def _risk(window: TrainingWindowSample) -> str:
    return str(getattr(window, "risk_level", "low") or "low")


def _realism_score(window: TrainingWindowSample) -> int:
    return int(getattr(window, "realism_score", 0) or 0)


def _finalized_index(window: TrainingWindowSample) -> int:
    return int(getattr(window, "finalized_index", 0) or 0)


def _safe_target_line(window: TrainingWindowSample) -> str | int:
    try:
        return target_original_line_number(window)
    except ValueError:
        return ""


def _risk_value(level: str) -> int:
    return {"low": 0, "medium": 1, "high": 2}.get(str(level).lower(), 1)
