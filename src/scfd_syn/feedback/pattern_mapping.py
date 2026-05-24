"""Map predictor failures back to the fixed family/subtype taxonomy."""

from __future__ import annotations

from scfd_syn.catalog.schema import TargetCatalog
from scfd_syn.schemas.feedback import FailureCase, PatternMappingResult


def map_failures_to_taxonomy(
    failures: list[FailureCase],
    catalog: TargetCatalog,
) -> list[PatternMappingResult]:
    return [map_failure_to_taxonomy(failure, catalog) for failure in failures]


def map_failure_to_taxonomy(failure: FailureCase, catalog: TargetCatalog) -> PatternMappingResult:
    if failure.subtype:
        resolved = catalog.get_subtype(failure.subtype)
        if resolved and (failure.family is None or resolved[0].family_id == failure.family):
            return PatternMappingResult(
                failure_id=failure.failure_id,
                family=resolved[0].family_id,
                subtype=resolved[1].subtype_id,
                confidence=1.0,
            )
        return PatternMappingResult(failure_id=failure.failure_id, unmapped_reason="unknown subtype id")

    if failure.family and catalog.get_family(failure.family):
        return PatternMappingResult(
            failure_id=failure.failure_id,
            family=failure.family,
            confidence=0.55,
            unmapped_reason="family-only mapping; subtype unavailable",
        )

    inferred = _infer_from_structure(failure, catalog)
    if inferred:
        family, subtype, confidence = inferred
        return PatternMappingResult(
            failure_id=failure.failure_id,
            family=family,
            subtype=subtype,
            confidence=confidence,
        )

    return PatternMappingResult(
        failure_id=failure.failure_id,
        unmapped_reason="no catalog id or structural pattern matched existing taxonomy",
    )


def _infer_from_structure(
    failure: FailureCase,
    catalog: TargetCatalog,
) -> tuple[str, str | None, float] | None:
    ctx = failure.structure_context
    haystack = " ".join(
        [
            ctx.get("statement_kind", ""),
            ctx.get("node_type", ""),
            ctx.get("parent_type", ""),
            ctx.get("role_in_parent", ""),
            ctx.get("source_line", ""),
            ctx.get("code_line", ""),
        ]
    ).lower()
    for fam in catalog.enabled_families():
        family_hit = fam.name.lower() in haystack or fam.family_id.lower() == haystack
        for subtype in fam.enabled_subtypes():
            patterns = [subtype.name, *subtype.eligible_statement_kinds, *subtype.eligible_node_patterns]
            if any(pattern and pattern.lower() in haystack for pattern in patterns):
                return fam.family_id, subtype.subtype_id, 0.75
        if family_hit:
            return fam.family_id, None, 0.45
    return None
