"""Subtype -> extractor registry.

Each subtype that can be template-extracted registers a callable here.
The registry is populated at import time by the extractors module.
"""

from __future__ import annotations

import logging
from typing import Callable

from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.template import StructuralTemplate

logger = logging.getLogger("scfd_syn.template")

ExtractorFn = Callable[[CandidateLocation], StructuralTemplate]

_REGISTRY: dict[str, ExtractorFn] = {}


class TemplateExtractionError(RuntimeError):
    """Raised when a subtype extractor cannot build a reliable template."""


def register_extractor(subtype_id: str, fn: ExtractorFn) -> None:
    """Register an extractor function for a subtype."""
    if subtype_id in _REGISTRY:
        logger.warning("Overwriting extractor for subtype %s", subtype_id)
    _REGISTRY[subtype_id] = fn


def get_extractor(subtype_id: str) -> ExtractorFn | None:
    """Look up the registered extractor for a subtype."""
    return _REGISTRY.get(subtype_id)


def registered_subtypes() -> list[str]:
    """Return sorted list of all registered subtype IDs."""
    return sorted(_REGISTRY.keys())


def has_extractor(subtype_id: str) -> bool:
    return subtype_id in _REGISTRY


def failed_template(
    candidate: CandidateLocation,
    subtype_id: str,
    reason: str,
    *,
    family_id: str | None = None,
) -> StructuralTemplate:
    """Create the common failure envelope used by registry and extractors."""
    family = family_id if family_id is not None else (subtype_id[:1] if subtype_id else "")
    return StructuralTemplate(
        template_id=f"tpl::{candidate.candidate_id}",
        candidate_id=candidate.candidate_id,
        family_id=family,
        subtype_id=subtype_id,
        statement_pattern=candidate.statement_pattern,
        site_family=candidate.site_family,
        policy_tier=candidate.policy_tier,
        edit_family=candidate.edit_family,
        operator_id=candidate.operator_id,
        operator_requires_ast=candidate.operator_requires_ast,
        operator_requires_context=candidate.operator_requires_context,
        catalog_ref=CatalogRef(family=family, subtype=subtype_id),
        function_source=candidate.function_source or "",
        target_line=candidate.source_line,
        target_line_number=candidate.original_line_number,
        target_line_offset=0,
        statement_kind=candidate.statement_kind,
        node_type=candidate.node_type,
        visible_symbols=list(candidate.symbol_context),
        context_window=[*candidate.context_before, candidate.source_line, *candidate.context_after],
        context_before=list(candidate.context_before),
        context_after=list(candidate.context_after),
        file_path=candidate.file_path,
        function_name=candidate.function_name,
        release=candidate.release,
        extraction_success=False,
        failure_reason=reason,
    )


def clear_registry() -> None:
    """For testing only."""
    _REGISTRY.clear()
