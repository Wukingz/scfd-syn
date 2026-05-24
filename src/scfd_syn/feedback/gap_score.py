"""Gap scoring from mapped predictor failures."""

from __future__ import annotations

from scfd_syn.catalog.schema import TargetCatalog
from scfd_syn.schemas.feedback import FailureCase, GapScore, PatternMappingResult


FAILURE_SEVERITY = {
    "false_negative": 1.0,
    "high_confidence_false_positive": 0.65,
    "boundary_case": 0.35,
}


def compute_gap_scores(
    failures: list[FailureCase],
    mappings: list[PatternMappingResult],
    catalog: TargetCatalog,
    *,
    smoothing: float = 0.25,
) -> tuple[dict[str, GapScore], dict[str, GapScore]]:
    """Return family and subtype gap scores over the existing catalog only."""
    by_id = {failure.failure_id: failure for failure in failures}
    family_scores = {
        fam.family_id: GapScore(key=fam.family_id, level="family", severity_sum=smoothing)
        for fam in catalog.enabled_families()
    }
    subtype_scores = {
        sub.subtype_id: GapScore(key=sub.subtype_id, level="subtype", severity_sum=smoothing)
        for fam in catalog.enabled_families()
        for sub in fam.enabled_subtypes()
    }

    for mapping in mappings:
        failure = by_id.get(mapping.failure_id)
        if failure is None or mapping.family is None:
            continue
        severity = _severity(failure) * max(mapping.confidence, 0.1)
        fam_score = family_scores.get(mapping.family)
        if fam_score:
            fam_score.count += 1
            fam_score.severity_sum += severity
        if mapping.subtype:
            sub_score = subtype_scores.get(mapping.subtype)
            if sub_score:
                sub_score.count += 1
                sub_score.severity_sum += severity

    _normalize(family_scores)
    _normalize(subtype_scores)
    return family_scores, subtype_scores


def _severity(failure: FailureCase) -> float:
    base = FAILURE_SEVERITY.get(failure.failure_type, 0.25)
    if failure.failure_type == "false_negative":
        return base + max(0.0, 0.5 - failure.predictor_score)
    if failure.failure_type == "high_confidence_false_positive":
        return base + max(0.0, failure.predictor_score - 0.9)
    return base


def _normalize(scores: dict[str, GapScore]) -> None:
    total = sum(score.severity_sum for score in scores.values()) or 1.0
    for score in scores.values():
        score.score = score.severity_sum / total
