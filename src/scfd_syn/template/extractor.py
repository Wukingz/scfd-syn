"""High-level template extraction API.

Takes a CandidateLocation and produces a StructuralTemplate by
dispatching to the appropriate subtype extractor via the registry.
"""

from __future__ import annotations

import logging

from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.template.registry import failed_template, get_extractor

import scfd_syn.template.extractors  # noqa: F401  — triggers registration

logger = logging.getLogger("scfd_syn.template")


def extract_template(candidate: CandidateLocation) -> StructuralTemplate:
    """Extract a StructuralTemplate from a CandidateLocation.

    Uses the primary_subtype_id to find the registered extractor.
    If no extractor is registered, returns a failed template.
    """
    subtype_id = _select_subtype(candidate)
    if not subtype_id:
        return failed_template(candidate, "", "candidate has no primary or eligible subtype")

    extractor = get_extractor(subtype_id)

    if extractor is None:
        logger.warning("No extractor for subtype %s", subtype_id)
        return failed_template(candidate, subtype_id, f"no registered extractor for subtype {subtype_id}")

    try:
        tpl = extractor(candidate)
        if tpl.extraction_success and not tpl.editable_slots:
            tpl.extraction_success = False
            tpl.failure_reason = "extractor produced no editable slots"
        return tpl
    except Exception as exc:
        logger.error("Extractor failed for %s: %s", candidate.candidate_id, exc)
        return failed_template(candidate, subtype_id, f"extractor error: {exc}")


def extract_templates(
    candidates: list[CandidateLocation],
) -> list[StructuralTemplate]:
    """Extract templates for a batch of candidates."""
    return [extract_template(c) for c in candidates]


def extraction_summary(templates: list[StructuralTemplate]) -> dict:
    """Summarise extraction results."""
    from collections import Counter

    total = len(templates)
    success = sum(1 for t in templates if t.extraction_success)
    failed = total - success

    failure_reasons: Counter[str] = Counter()
    subtype_counts: Counter[str] = Counter()
    slot_type_counts: Counter[str] = Counter()

    for t in templates:
        if t.extraction_success:
            subtype_counts[t.subtype_id] += 1
            for s in t.editable_slots:
                slot_type_counts[s.slot_type] += 1
        else:
            failure_reasons[t.failure_reason] += 1

    avg_slots = (
        sum(len(t.editable_slots) for t in templates if t.extraction_success) / success
        if success > 0 else 0.0
    )

    return {
        "total": total,
        "success": success,
        "failed": failed,
        "success_rate": round(success / total, 4) if total > 0 else 0.0,
        "avg_slots_per_template": round(avg_slots, 2),
        "per_subtype": dict(subtype_counts.most_common()),
        "slot_types_used": dict(slot_type_counts.most_common()),
        "failure_reasons": dict(failure_reasons.most_common()),
    }


def _select_subtype(candidate: CandidateLocation) -> str:
    """Use primary subtype, falling back to the first eligible subtype."""
    if candidate.primary_subtype_id:
        return candidate.primary_subtype_id
    if candidate.eligible_subtypes:
        return candidate.eligible_subtypes[0].subtype_id
    return ""
