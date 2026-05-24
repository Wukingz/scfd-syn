"""End-to-end SCFD-Syn v2 chain audit artifact."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scfd_syn.utils.io import read_json, read_jsonl, write_json


BANNED_PATTERNS = {
    "other.generated_artifact",
    "other.unknown",
    "package",
    "import",
    "annotation",
    "class_declaration",
    "method_signature",
    "brace_only",
    "comment",
}


def write_v2_chain_audit(*, artifacts_root: Path, round_index: int, output_dir: Path) -> Path:
    audit = build_v2_chain_audit(artifacts_root=artifacts_root, round_index=round_index)
    return write_json(output_dir / f"round_{round_index}" / "v2_chain_audit.json", audit)


def build_v2_chain_audit(*, artifacts_root: Path, round_index: int) -> dict[str, Any]:
    candidates = _read_jsonl(artifacts_root / "candidates" / f"round_{round_index}" / "candidates.jsonl")
    requests = _read_jsonl(artifacts_root / "generation" / f"round_{round_index}" / "generation_requests.jsonl")
    samples = _read_jsonl(artifacts_root / "generation" / f"round_{round_index}" / "generated_samples.jsonl")
    accepted = _read_jsonl(artifacts_root / "validation" / f"round_{round_index}" / "accepted_samples.jsonl")
    reports = _read_jsonl(artifacts_root / "validation" / f"round_{round_index}" / "validation_reports.jsonl")
    candidate_summary = _read_json(artifacts_root / "candidates" / f"round_{round_index}" / "selection_summary.json")
    generation_summary = _read_json(artifacts_root / "generation" / f"round_{round_index}" / "generation_summary.json")
    validation_summary = _read_json(artifacts_root / "validation" / f"round_{round_index}" / "validation_summary.json")
    feedback_summary = _read_json(artifacts_root / "feedback" / f"round_{round_index}" / "feedback_summary.json")
    return {
        "round_index": round_index,
        "stage_pass": {
            "candidate_metadata": _metadata_missing(candidates) == 0,
            "generation_metadata": int(generation_summary.get("missing_v2_metadata", len(samples))) == 0,
            "validation_metadata": int(validation_summary.get("report_metadata_missing", len(reports))) == 0,
            "no_banned_accepted": _banned_leaks(accepted) == 0,
            "feedback_artifact": bool(feedback_summary),
        },
        "counts": {
            "candidates": len(candidates),
            "requests": len(requests),
            "samples": len(samples),
            "accepted": len(accepted),
            "reports": len(reports),
        },
        "banned_leakage_count": _banned_leaks(accepted),
        "metadata_missing": {
            "candidates": _metadata_missing(candidates),
            "requests": _metadata_missing(requests),
            "samples": _metadata_missing(samples),
            "accepted": _metadata_missing(accepted),
            "reports": _metadata_missing(reports),
        },
        "candidate_distribution": candidate_summary.get("per_statement_pattern", {}),
        "generation_distribution": generation_summary.get("per_statement_pattern", {}),
        "accepted_pattern_distribution": validation_summary.get("pattern_distribution", {}),
        "accepted_operator_distribution": validation_summary.get("operator_distribution", {}),
        "accepted_site_distribution": validation_summary.get("site_family_distribution", {}),
        "quick_eval_status": feedback_summary.get("quick_eval_status", "missing_or_failed"),
        "arm_weight_changes": feedback_summary.get("directive_bundle", {}).get("arm_weight_overrides", {}),
        "ast_stats": candidate_summary.get("selection_stats", {}),
    }


def _read_json(path: Path) -> dict[str, Any]:
    return read_json(path) if path.exists() else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.exists() else []


def _metadata_missing(rows: list[dict[str, Any]]) -> int:
    required = ["statement_pattern", "edit_family", "operator_id"]
    return sum(1 for row in rows if any(not row.get(key) for key in required))


def _banned_leaks(rows: list[dict[str, Any]]) -> int:
    return sum(
        1
        for row in rows
        if row.get("statement_pattern") in BANNED_PATTERNS
        or row.get("site_family") == "E"
        or row.get("edit_family") == "M5"
    )
