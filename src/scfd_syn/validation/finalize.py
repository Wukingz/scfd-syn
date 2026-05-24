"""Final project-profile-aware sampling for quality-passed validation samples."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scfd_syn.policy.generation_policy import PatternGenerationPolicy
from scfd_syn.schemas.validation import AcceptedSample
from scfd_syn.utils.io import read_jsonl, write_json, write_jsonl


def finalize_samples(
    quality_passed_path: Path,
    output_dir: Path,
    *,
    pattern_policy: PatternGenerationPolicy | None = None,
    target_count: int,
    max_risk: str | None = None,
    min_realism_score: int = 0,
) -> tuple[list[AcceptedSample], dict[str, Any], dict[str, Path]]:
    """Select final training samples from quality-passed samples.

    Validation decides whether a sample is good enough. This finalizer decides
    which good samples enter training, using project-profile pattern budgets
    when available.  The optional *min_realism_score* (1-5) filters out samples
    whose realism score is below the threshold.
    """
    if target_count <= 0:
        raise ValueError("target_count must be positive")
    samples = [AcceptedSample(**rec) for rec in read_jsonl(quality_passed_path)]
    eligible = _filter_by_risk(samples, max_risk)
    eligible = _filter_by_realism(eligible, min_realism_score)
    effective_target = min(target_count, len(eligible))
    selected = _select_by_profile(eligible, pattern_policy, effective_target)
    summary = _summary(samples, eligible, selected, pattern_policy, target_count, effective_target, max_risk, min_realism_score)
    paths = export_finalized_samples(selected, summary, output_dir)
    return selected, summary, paths


def export_finalized_samples(
    selected: list[AcceptedSample],
    summary: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "accepted": write_jsonl(output_dir / "accepted_samples.jsonl", [_dump(sample) for sample in selected]),
        "summary": write_json(output_dir / "final_sampling_summary.json", summary),
    }


def _select_by_profile(
    samples: list[AcceptedSample],
    pattern_policy: PatternGenerationPolicy | None,
    target_count: int,
) -> list[AcceptedSample]:
    if target_count <= 0 or not samples:
        return []

    by_pattern: dict[str, list[AcceptedSample]] = defaultdict(list)
    for sample in samples:
        by_pattern[sample.statement_pattern or "unknown"].append(sample)
    for pattern_samples in by_pattern.values():
        pattern_samples.sort(key=_sample_rank)

    allocations = _allocate_pattern_counts(by_pattern, pattern_policy, target_count)
    selected: list[AcceptedSample] = []
    selected_ids: set[str] = set()
    for pattern in sorted(allocations):
        take = allocations[pattern]
        chosen = by_pattern.get(pattern, [])[:take]
        selected.extend(chosen)
        selected_ids.update(sample.sample_id for sample in chosen)

    if len(selected) < target_count:
        remaining = [
            sample
            for sample in samples
            if sample.sample_id not in selected_ids
        ]
        remaining.sort(key=_sample_rank)
        selected.extend(remaining[: target_count - len(selected)])

    selected.sort(key=_sample_rank)
    return selected[:target_count]


def _allocate_pattern_counts(
    by_pattern: dict[str, list[AcceptedSample]],
    pattern_policy: PatternGenerationPolicy | None,
    target_count: int,
) -> dict[str, int]:
    available = {pattern: len(samples) for pattern, samples in by_pattern.items()}
    weights = {
        pattern: _pattern_budget(pattern_policy, pattern)
        for pattern in available
    }
    if not any(weight > 0 for weight in weights.values()):
        weights = {pattern: 1.0 for pattern in available}

    positive_total = sum(max(weight, 0.0) for weight in weights.values())
    raw_targets = {
        pattern: (target_count * max(weight, 0.0) / positive_total)
        for pattern, weight in weights.items()
    }
    allocations = {
        pattern: min(int(math.floor(raw)), available[pattern])
        for pattern, raw in raw_targets.items()
    }
    remaining = target_count - sum(allocations.values())
    while remaining > 0:
        candidates = [
            pattern for pattern, count in allocations.items()
            if count < available[pattern]
        ]
        if not candidates:
            break
        candidates.sort(
            key=lambda pattern: (
                -(raw_targets[pattern] - math.floor(raw_targets[pattern])),
                -weights[pattern],
                pattern,
            )
        )
        chosen = candidates[0]
        allocations[chosen] += 1
        remaining -= 1
        raw_targets[chosen] = math.floor(raw_targets[chosen])
    return allocations


def _pattern_budget(pattern_policy: PatternGenerationPolicy | None, pattern: str) -> float:
    if pattern_policy is None:
        return 0.0
    return max(float(pattern_policy.entry_for(pattern).budget), 0.0)


def _filter_by_realism(samples: list[AcceptedSample], min_realism_score: int) -> list[AcceptedSample]:
    if min_realism_score <= 0:
        return samples
    return [
        sample for sample in samples
        if sample.realism_score >= min_realism_score
    ]


def _filter_by_risk(samples: list[AcceptedSample], max_risk: str | None) -> list[AcceptedSample]:
    if not max_risk:
        return samples
    max_value = _risk_value(max_risk)
    return [
        sample for sample in samples
        if _risk_value(sample.risk_level or "low") <= max_value
    ]


def _risk_value(level: str) -> int:
    return {"low": 0, "medium": 1, "high": 2}.get(level, 1)


def _sample_rank(sample: AcceptedSample) -> tuple[int, int, int, str, str]:
    risk_rank = _risk_value(sample.risk_level or "low")
    # Negate realism_score so higher scores sort first
    realism_rank = -(sample.realism_score if sample.realism_score else 0)
    return (
        risk_rank,
        realism_rank,
        len(sample.validation_warnings),
        sample.statement_pattern or "",
        sample.sample_id,
    )


def _summary(
    quality_passed: list[AcceptedSample],
    eligible: list[AcceptedSample],
    selected: list[AcceptedSample],
    pattern_policy: PatternGenerationPolicy | None,
    requested_target_count: int,
    effective_target_count: int,
    max_risk: str | None,
    min_realism_score: int = 0,
) -> dict[str, Any]:
    shortage = _pattern_shortage(eligible, selected, pattern_policy, requested_target_count)
    return {
        "quality_passed": len(quality_passed),
        "eligible_quality_passed": len(eligible),
        "requested_target_count": requested_target_count,
        "effective_target_count": effective_target_count,
        "final_accepted": len(selected),
        "distribution_finalized": True,
        "budget_source": pattern_policy.budget_source if pattern_policy else "none",
        "max_risk": max_risk,
        "min_realism_score": min_realism_score,
        "risk_filter_shortage": max(0, requested_target_count - len(eligible)),
        "realism_score_distribution": dict(sorted(Counter(str(s.realism_score) for s in selected).items())),
        "quality_pattern_distribution": dict(sorted(Counter(_pattern(sample) for sample in quality_passed).items())),
        "eligible_pattern_distribution": dict(sorted(Counter(_pattern(sample) for sample in eligible).items())),
        "final_pattern_distribution": dict(sorted(Counter(_pattern(sample) for sample in selected).items())),
        "risk_level_distribution": dict(sorted(Counter(sample.risk_level or "low" for sample in selected).items())),
        "warning_count": sum(len(sample.validation_warnings) for sample in selected),
        "pattern_shortage": shortage,
    }


def _pattern_shortage(
    eligible: list[AcceptedSample],
    selected: list[AcceptedSample],
    pattern_policy: PatternGenerationPolicy | None,
    requested_target_count: int,
) -> dict[str, dict[str, int]]:
    eligible_counts = Counter(_pattern(sample) for sample in eligible)
    selected_counts = Counter(_pattern(sample) for sample in selected)
    if pattern_policy is None:
        patterns = set(eligible_counts) | set(selected_counts)
        targets = {pattern: 0 for pattern in patterns}
    else:
        weights = {
            pattern: max(float(entry.budget), 0.0)
            for pattern, entry in pattern_policy.entries.items()
            if max(float(entry.budget), 0.0) > 0
        }
        total_weight = sum(weights.values())
        targets = {
            pattern: int(round(requested_target_count * weight / total_weight))
            for pattern, weight in weights.items()
        } if total_weight > 0 else {}
        patterns = set(targets) | set(eligible_counts) | set(selected_counts)
    report: dict[str, dict[str, int]] = {}
    for pattern in sorted(patterns):
        target = targets.get(pattern, 0)
        available = eligible_counts.get(pattern, 0)
        selected_count = selected_counts.get(pattern, 0)
        shortage = max(0, target - available)
        if target or available or selected_count:
            report[pattern] = {
                "target": target,
                "available": available,
                "selected": selected_count,
                "shortage": shortage,
            }
    return report


def _pattern(sample: AcceptedSample) -> str:
    return sample.statement_pattern or "unknown"


def _dump(model: Any) -> dict[str, Any]:
    return model.model_dump(mode="json") if hasattr(model, "model_dump") else dict(model)
