"""Build arm-level downstream rewards from accepted samples and quick-eval metrics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from scfd_syn.feedback.controller import make_arm
from scfd_syn.schemas.validation import AcceptedSample
from scfd_syn.utils.io import read_json, read_jsonl, write_jsonl


def build_arm_rewards_from_artifacts(
    *,
    accepted_samples_path: Path,
    validation_reports_path: Path | None = None,
    baseline_metrics_path: Path | None = None,
    full_metrics_path: Path | None = None,
    output_path: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Return arm reward records and quick-eval status.

    Missing metrics are not fatal; callers still get an empty reward file.
    """
    report_records = read_jsonl(validation_reports_path) if validation_reports_path and validation_reports_path.exists() else []
    baseline = _read_metrics(baseline_metrics_path)
    full = _read_metrics(full_metrics_path)
    if baseline is None or full is None:
        records: list[dict[str, Any]] = []
        if output_path:
            write_jsonl(output_path, records)
        return records, "missing_or_failed"

    accepted = [AcceptedSample(**rec) for rec in read_jsonl(accepted_samples_path)] if accepted_samples_path.exists() else []
    if not accepted:
        records = []
        if output_path:
            write_jsonl(output_path, records)
        return records, "missing_or_failed"

    deltas = {
        "delta_valid_auc": _metric(full, "valid_auc") - _metric(baseline, "valid_auc"),
        "delta_pr_auc": _metric(full, "pr_auc") - _metric(baseline, "pr_auc"),
        "cross_release_auc": _metric(full, "cross_release_auc"),
        "false_positive_shift": max(_metric(full, "false_positive_rate") - _metric(baseline, "false_positive_rate"), 0.0),
    }
    accepted_by_arm = Counter(_arm_for(sample) for sample in accepted)
    success_by_arm = _validation_success_by_arm(report_records)
    total_accepted = max(len(accepted), 1)
    total_reports = max(len(report_records), total_accepted)
    sample_by_arm = {_arm_for(sample): sample for sample in accepted}

    records = []
    for arm, count in sorted(accepted_by_arm.items()):
        sample = sample_by_arm[arm]
        share = count / total_accepted
        records.append({
            "arm": arm,
            "statement_pattern": sample.statement_pattern,
            "site_family": sample.site_family,
            "edit_family": sample.edit_family,
            "operator_id": sample.operator_id,
            "acceptance_rate": round(share, 6),
            "validation_success_rate": round(success_by_arm.get(arm, count) / total_reports, 6),
            "delta_valid_auc": round(deltas["delta_valid_auc"] * share, 6),
            "delta_pr_auc": round(deltas["delta_pr_auc"] * share, 6),
            "cross_release_auc": round(deltas["cross_release_auc"], 6),
            "false_positive_shift": round(deltas["false_positive_shift"] * share, 6),
        })
    if output_path:
        write_jsonl(output_path, records)
    return records, "ok"


def _arm_for(sample: AcceptedSample) -> str:
    return make_arm(sample.statement_pattern, sample.edit_family, sample.operator_id)


def _validation_success_by_arm(records: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for rec in records:
        if not rec.get("accepted"):
            continue
        arm = make_arm(
            str(rec.get("statement_pattern", "")),
            str(rec.get("edit_family", "")),
            str(rec.get("operator_id", "")),
        )
        counts[arm] += 1
    return counts


def _read_metrics(path: Path | None) -> dict[str, Any] | None:
    if not path or not path.exists():
        return None
    data = read_json(path)
    return data if isinstance(data, dict) else None


def _metric(metrics: dict[str, Any], key: str) -> float:
    aliases = {
        "valid_auc": ["valid_auc", "auc", "validation_auc"],
        "pr_auc": ["pr_auc", "valid_pr_auc", "average_precision"],
        "cross_release_auc": ["cross_release_auc", "cross_project_auc"],
        "false_positive_rate": ["false_positive_rate", "fpr"],
    }
    for name in aliases.get(key, [key]):
        if name in metrics:
            return float(metrics.get(name) or 0.0)
    nested = metrics.get("predictor")
    if isinstance(nested, dict):
        return _metric(nested, key)
    return 0.0
