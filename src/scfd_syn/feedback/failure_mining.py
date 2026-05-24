"""Mine structured predictor failures for feedback reweighting."""

from __future__ import annotations

from typing import Any

from scfd_syn.schemas.feedback import FailureCase
from scfd_syn.utils.hash import hash_string


def mine_failures(
    prediction_records: list[dict[str, Any]],
    *,
    false_negative_threshold: float = 0.5,
    false_positive_threshold: float = 0.9,
    boundary_low: float = 0.4,
    boundary_high: float = 0.6,
) -> list[FailureCase]:
    """Extract false negatives, high-confidence false positives, and boundary cases."""
    failures: list[FailureCase] = []
    for rec in prediction_records:
        score = _float(rec.get("score", rec.get("predictor_score", rec.get("probability", 0.0))))
        label = _label(rec)
        predicted = 1 if score >= false_negative_threshold else 0
        failure_type = ""
        reason = ""
        if label == 1 and score < false_negative_threshold:
            failure_type = "false_negative"
            reason = "positive line scored below decision threshold"
        elif label == 0 and score >= false_positive_threshold:
            failure_type = "high_confidence_false_positive"
            reason = "negative line scored with high confidence"
        elif boundary_low <= score <= boundary_high:
            failure_type = "boundary_case"
            reason = "score is near the decision boundary"
        if not failure_type:
            continue

        failures.append(
            FailureCase(
                failure_id=_failure_id(rec, failure_type),
                failure_type=failure_type,
                project=str(rec.get("project", "")),
                release=str(rec.get("release", "")),
                file_path=str(rec.get("file_path", rec.get("filename", ""))),
                line_number=int(rec.get("line_number", rec.get("filtered_line_number", 0)) or 0),
                family=rec.get("family") or rec.get("family_id"),
                subtype=rec.get("subtype") or rec.get("subtype_id"),
                structure_context=_structure_context(rec),
                predictor_score=score,
                true_label=label,
                predicted_label=predicted,
                reason=reason,
            )
        )
    return failures


def _label(rec: dict[str, Any]) -> int:
    raw = rec.get("true_label", rec.get("line-label", rec.get("line_label", 0)))
    if isinstance(raw, str):
        return 1 if raw.lower() in {"1", "true", "yes"} else 0
    return int(bool(raw))


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _structure_context(rec: dict[str, Any]) -> dict[str, str]:
    keys = ("statement_kind", "node_type", "parent_type", "role_in_parent", "source_line", "code_line")
    return {key: str(rec[key]) for key in keys if rec.get(key) not in (None, "")}


def _failure_id(rec: dict[str, Any], failure_type: str) -> str:
    seed = "|".join(
        str(rec.get(key, ""))
        for key in ("project", "release", "file_path", "filename", "line_number", "score")
    )
    return f"failure::{failure_type}::{hash_string(seed)[:12]}"
