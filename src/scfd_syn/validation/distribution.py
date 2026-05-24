"""Distributional plausibility and batch quota validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from scfd_syn.policy.generation_policy import PatternGenerationPolicy, PolicyTier
from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.schemas.validation import ValidationPass, ValidationPassResult


@dataclass
class DistributionController:
    """Batch distribution observer.

    Validation no longer uses this controller as a hard quota gate. It is kept
    as a compatibility helper for reporting projected distribution pressure.
    Final pattern-budget sampling happens after validation.
    """

    policy: PatternGenerationPolicy
    max_pattern_share: float = 0.35
    max_low_count_share: float = 0.08
    min_samples_before_quota: int = 10
    counts: Counter[str] = field(default_factory=Counter)
    total_seen: int = 0

    def validate_quota(self, pattern: str) -> tuple[bool, str, dict[str, Any]]:
        entry = self.policy.entry_for(pattern)
        projected_total = self.total_seen + 1
        projected_count = self.counts[pattern] + 1
        share = projected_count / max(projected_total, 1)
        details = {
            "pattern": pattern,
            "projected_share": round(share, 4),
            "current_count": self.counts[pattern],
            "total_seen": self.total_seen,
            "min_samples_before_quota": self.min_samples_before_quota,
            "tier": entry.tier.value,
        }
        if entry.tier == PolicyTier.DISABLED:
            return False, "disabled pattern", details
        if entry.tier == PolicyTier.ABLATION_ONLY:
            return False, "ablation-only pattern outside ablation run", details
        if projected_total < self.min_samples_before_quota:
            return True, "within warmup quota", details
        if share > self.max_pattern_share:
            details["quota_warning"] = True
            return True, "pattern quota exceeded", details
        if entry.defect_count and entry.defect_count < 100 and share > self.max_low_count_share:
            details["quota_warning"] = True
            return True, "low-count high-lift quota exceeded", details
        return True, "within quota", details

    def record_accept(self, pattern: str) -> None:
        self.counts[pattern] += 1
        self.total_seen += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "total_seen": self.total_seen,
            "pattern_counts": dict(self.counts),
        }


def validate_distributional_plausibility(
    sample: GeneratedSample,
    template: StructuralTemplate,
    policy: PatternGenerationPolicy,
    controller: DistributionController | None = None,
) -> ValidationPassResult:
    pattern = sample.statement_pattern or template.statement_pattern or sample.metadata.get("statement_pattern", "")
    entry = policy.entry_for(pattern)
    details: dict[str, Any] = {
        "pattern": pattern,
        "pattern_tier": entry.tier.value,
        "discriminability": entry.discriminability,
        "lift": entry.lift,
        "defect_count": entry.defect_count,
        "artifact_flag": pattern == "other.generated_artifact",
    }
    if entry.is_disabled:
        details["plausibility_decision"] = "reject"
        details["quota_reason"] = "disabled_or_artifact_pattern"
        return ValidationPassResult(
            pass_name=ValidationPass.PLAUSIBILITY,
            passed=False,
            message="distributional plausibility rejected disabled/artifact pattern",
            details=details,
        )

    if entry.discriminability < -0.15:
        details["plausibility_decision"] = "reject"
        details["quota_reason"] = "negative_discriminability"
        return ValidationPassResult(
            pass_name=ValidationPass.PLAUSIBILITY,
            passed=False,
            message="distributional plausibility rejected clean-enriched pattern",
            details=details,
        )

    if -0.15 <= entry.discriminability <= 0.15:
        details["plausibility_decision"] = "quota_limited"
    else:
        details["plausibility_decision"] = "pass"

    if controller:
        ok, reason, quota_details = controller.validate_quota(pattern)
        details["quota_reason"] = reason
        details["batch_distribution_snapshot"] = controller.snapshot()
        details.update({f"quota_{k}": v for k, v in quota_details.items()})
        if not ok:
            return ValidationPassResult(
                pass_name=ValidationPass.DISTRIBUTION,
                passed=False,
                message=reason,
                details=details,
            )
        if quota_details.get("quota_warning"):
            details["warnings"] = [reason]

    return ValidationPassResult(
        pass_name=ValidationPass.PLAUSIBILITY,
        passed=True,
        message="distributional plausibility passed",
        details=details,
    )
