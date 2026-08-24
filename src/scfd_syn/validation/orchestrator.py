"""Validation pipeline orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.schemas.validation import AcceptedSample, ValidationPass, ValidationReport
from scfd_syn.utils.io import read_jsonl, write_json, write_jsonl
from scfd_syn.utils.logging import get_validation_logger
from scfd_syn.validation.dedup import DedupState, validate_dedup
from scfd_syn.validation.label_alignment import LineMappingIndex, validate_label_alignment
from scfd_syn.validation.realism import validate_realism
from scfd_syn.validation.semantic import validate_semantic
from scfd_syn.validation.structure import validate_structure
from scfd_syn.validation.syntax import validate_syntax
from scfd_syn.validation.distribution import validate_distributional_plausibility
from scfd_syn.policy.generation_policy import PatternGenerationPolicy


def validate_sample(
    sample: GeneratedSample,
    template: StructuralTemplate,
    mapping: LineMappingIndex,
    dedup_state: DedupState,
    pattern_policy: PatternGenerationPolicy | None = None,
) -> tuple[ValidationReport, AcceptedSample | None]:
    pass_results = [
        validate_syntax(sample, template),
    ]
    if pass_results[-1].passed:
        pass_results.append(validate_structure(sample, template))
    if pass_results[-1].passed:
        pass_results.append(validate_semantic(sample, template))
    if pass_results[-1].passed:
        pass_results.append(validate_dedup(sample, dedup_state))
    if pass_results[-1].passed:
        pass_results.append(validate_label_alignment(sample, template, mapping))
    if pass_results[-1].passed and pattern_policy is not None:
        pass_results.append(
            validate_distributional_plausibility(
                sample,
                template,
                pattern_policy,
            )
        )

    # Realism scoring: non-blocking, runs on all accepted samples
    if all(res.passed for res in pass_results):
        pass_results.append(validate_realism(sample, template))

    failed = next((res for res in pass_results if not res.passed), None)
    metadata = _v2_metadata(sample, template)
    warnings = _collect_warnings(pass_results)
    risk_level = _max_risk_level(pass_results, warnings)
    report = ValidationReport(
        sample_id=sample.sample_id,
        catalog_ref=sample.catalog_ref,
        statement_pattern=metadata["statement_pattern"],
        policy_tier=metadata["policy_tier"],
        site_family=metadata["site_family"],
        edit_family=metadata["edit_family"],
        operator_id=metadata["operator_id"],
        pass_results=pass_results,
        accepted=failed is None,
        rejection_reason=failed.message if failed else None,
        failed_stage=failed.pass_name if failed else None,
        warnings=warnings,
        risk_level=risk_level,
        details={"template_id": template.template_id, "quality_validation_only": True},
    )
    accepted = _accepted_sample(sample, template, report) if report.accepted else None
    return report, accepted


def validate_samples(
    samples: list[GeneratedSample],
    templates: dict[str, StructuralTemplate],
    mapping: LineMappingIndex,
    pattern_policy: PatternGenerationPolicy | None = None,
) -> tuple[list[ValidationReport], list[AcceptedSample], dict[str, Any]]:
    logger = get_validation_logger()
    dedup_state = DedupState()
    reports: list[ValidationReport] = []
    accepted: list[AcceptedSample] = []

    for sample in samples:
        template_id = sample.metadata.get("template_id", "")
        template = templates.get(template_id)
        if template is None:
            report = ValidationReport(
                sample_id=sample.sample_id,
                catalog_ref=sample.catalog_ref,
                statement_pattern=sample.statement_pattern or sample.metadata.get("statement_pattern", ""),
                site_family=sample.site_family or sample.metadata.get("site_family", ""),
                edit_family=sample.edit_family or sample.metadata.get("edit_family", ""),
                operator_id=sample.operator_id or sample.metadata.get("operator_id", sample.metadata.get("operator", "")),
                accepted=False,
                rejection_reason="template not found",
                failed_stage=ValidationPass.SYNTAX,
                risk_level="low",
                details={"template_id": template_id},
            )
            reports.append(report)
            logger.info("rejected sample %s stage=syntax reason=template not found", sample.sample_id)
            continue
        report, accepted_sample = validate_sample(
            sample,
            template,
            mapping,
            dedup_state,
            pattern_policy=pattern_policy,
        )
        reports.append(report)
        if accepted_sample:
            accepted.append(accepted_sample)
            logger.info("accepted sample %s", sample.sample_id)
        else:
            stage = report.failed_stage.value if report.failed_stage else "unknown"
            logger.info("rejected sample %s stage=%s reason=%s", sample.sample_id, stage, report.rejection_reason)

    summary = {
        "total": len(samples),
        "accepted": len(accepted),
        "quality_passed": len(accepted),
        "final_accepted": None,
        "distribution_finalized": False,
        "rejected": len(samples) - len(accepted),
        "quality_failed": len(samples) - len(accepted),
        "rejection_reasons": _rejection_counts(reports),
        "warning_counts": _warning_counts(reports),
        "risk_level_distribution": _risk_level_counts(reports),
        "pattern_distribution": _pattern_counts(accepted),
        "operator_distribution": _operator_counts(accepted),
        "policy_tier_distribution": _policy_tier_counts(accepted),
        "site_family_distribution": _site_family_counts(accepted),
        "edit_family_distribution": _edit_family_counts(accepted),
        "report_metadata_missing": _report_metadata_missing(reports),
        "realism_score_distribution": _realism_score_counts(accepted),
    }
    return reports, accepted, summary


def validate_from_artifacts(
    samples_path: Path,
    templates_path: Path,
    output_dir: Path,
    mapping: LineMappingIndex,
    pattern_policy: PatternGenerationPolicy | None = None,
) -> tuple[list[ValidationReport], list[AcceptedSample], dict[str, Any], dict[str, Path]]:
    samples = [GeneratedSample(**rec) for rec in read_jsonl(samples_path)]
    templates = [StructuralTemplate(**rec) for rec in read_jsonl(templates_path)]
    template_map = {tpl.template_id: tpl for tpl in templates}
    reports, accepted, summary = validate_samples(samples, template_map, mapping, pattern_policy=pattern_policy)
    paths = export_validation_artifacts(reports, accepted, summary, output_dir)
    return reports, accepted, summary, paths


def export_validation_artifacts(
    reports: list[ValidationReport],
    accepted: list[AcceptedSample],
    summary: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rejected = [report for report in reports if not report.accepted]
    return {
        "reports": write_jsonl(output_dir / "validation_reports.jsonl", [_dump(r) for r in reports]),
        "quality_passed": write_jsonl(output_dir / "quality_passed_samples.jsonl", [_dump(a) for a in accepted]),
        "quality_failed": write_jsonl(output_dir / "quality_failed_samples.jsonl", [_dump(r) for r in rejected]),
        "accepted": write_jsonl(output_dir / "accepted_samples.jsonl", [_dump(a) for a in accepted]),
        "rejected": write_jsonl(output_dir / "rejected_samples.jsonl", [_dump(r) for r in rejected]),
        "summary": write_json(output_dir / "validation_summary.json", summary),
    }


def _accepted_sample(sample: GeneratedSample, template: StructuralTemplate, report: ValidationReport) -> AcceptedSample:
    realism_result = next(
        (res for res in report.pass_results if res.pass_name == ValidationPass.REALISM),
        None,
    )
    realism_score = realism_result.details.get("realism_score", 0) if realism_result else 0
    realism_flags = realism_result.details.get("realism_flags", []) if realism_result else []
    alignment_result = next(
        (res for res in report.pass_results if res.pass_name == ValidationPass.LABEL_ALIGN),
        None,
    )
    align_detail = alignment_result.details.get("alignment", {}) if alignment_result else {}
    filtered_lines = align_detail.get("filtered_aligned_lines", []) if isinstance(align_detail, dict) else []
    original_lines = align_detail.get("original_aligned_lines", []) if isinstance(align_detail, dict) else []
    local_lines = align_detail.get("function_local_lines", []) if isinstance(align_detail, dict) else []
    labels = align_detail.get("aligned_line_labels", []) if isinstance(align_detail, dict) else []
    metadata = _v2_metadata(sample, template)
    return AcceptedSample(
        sample_id=sample.sample_id,
        template_id=template.template_id,
        catalog_ref=sample.catalog_ref,
        release=template.release,
        original_file=template.file_path,
        original_line_number=original_lines[0] if original_lines else template.target_line_number,
        original_line=template.target_line,
        original_line_label=int(labels[0]) if labels else None,
        replacement_physical_lines=max(1, len((sample.edited_line or "").splitlines())),
        filtered_line_number=filtered_lines[0] if filtered_lines else None,
        function_local_line_number=local_lines[0] if local_lines else None,
        aligned_original_lines=original_lines,
        aligned_filtered_lines=filtered_lines,
        aligned_line_labels=labels,
        edited_line=sample.edited_line or (sample.changed_lines[0] if sample.changed_lines else ""),
        edited_function=sample.edited_function or "",
        round_index=sample.round_index,
        statement_pattern=metadata["statement_pattern"],
        policy_tier=metadata["policy_tier"],
        site_family=metadata["site_family"],
        defect_count=int(metadata["defect_count"]),
        discriminability=float(metadata["discriminability"]),
        lift=float(metadata["lift"]),
        edit_family=metadata["edit_family"],
        operator_id=metadata["operator_id"],
        validation_warnings=report.warnings,
        risk_level=report.risk_level,
        realism_score=int(realism_score),
        realism_flags=list(realism_flags) if isinstance(realism_flags, list) else [],
    )


def _v2_metadata(sample: GeneratedSample, template: StructuralTemplate) -> dict[str, object]:
    pattern = sample.statement_pattern or template.statement_pattern or sample.metadata.get("statement_pattern", "")
    return {
        "statement_pattern": pattern,
        "policy_tier": template.policy_tier or sample.metadata.get("policy_tier", ""),
        "site_family": sample.site_family or template.site_family or sample.metadata.get("site_family", ""),
        "edit_family": sample.edit_family or template.edit_family or sample.metadata.get("edit_family", ""),
        "operator_id": sample.operator_id or template.operator_id or sample.metadata.get("operator_id", sample.metadata.get("operator", "")),
        "defect_count": sample.metadata.get("defect_count", 0),
        "discriminability": sample.metadata.get("discriminability", 0.0),
        "lift": sample.metadata.get("lift", 1.0),
    }


def _rejection_counts(reports: list[ValidationReport]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for report in reports:
        if report.accepted:
            continue
        stage = report.failed_stage.value if report.failed_stage else "unknown"
        key = f"{stage}:{report.rejection_reason}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _warning_counts(reports: list[ValidationReport]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for report in reports:
        for warning in report.warnings:
            counts[warning] = counts.get(warning, 0) + 1
    return dict(sorted(counts.items()))


def _risk_level_counts(reports: list[ValidationReport]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for report in reports:
        key = report.risk_level or "low"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _pattern_counts(accepted: list[AcceptedSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in accepted:
        key = sample.statement_pattern or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _operator_counts(accepted: list[AcceptedSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in accepted:
        key = sample.operator_id or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _policy_tier_counts(accepted: list[AcceptedSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in accepted:
        key = sample.policy_tier or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _site_family_counts(accepted: list[AcceptedSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in accepted:
        key = sample.site_family or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _edit_family_counts(accepted: list[AcceptedSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in accepted:
        key = sample.edit_family or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _realism_score_counts(accepted: list[AcceptedSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in accepted:
        key = str(sample.realism_score)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _report_metadata_missing(reports: list[ValidationReport]) -> int:
    return sum(
        1
        for report in reports
        if not report.statement_pattern or not report.site_family or not report.edit_family or not report.operator_id
    )


def _dump(model: Any) -> dict[str, Any]:
    return model.model_dump(mode="json") if hasattr(model, "model_dump") else dict(model)


def _collect_warnings(pass_results: list[Any]) -> list[str]:
    warnings: list[str] = []
    for result in pass_results:
        raw = result.details.get("warnings", []) if isinstance(result.details, dict) else []
        if isinstance(raw, str):
            warnings.append(raw)
        elif isinstance(raw, list):
            warnings.extend(str(item) for item in raw)
    return sorted(set(warnings))


def _max_risk_level(pass_results: list[Any], warnings: list[str]) -> str:
    order = {"low": 0, "medium": 1, "high": 2}
    max_level = "medium" if warnings else "low"
    for result in pass_results:
        if not isinstance(result.details, dict):
            continue
        level = str(result.details.get("risk_level", ""))
        if order.get(level, -1) > order[max_level]:
            max_level = level
    return max_level
