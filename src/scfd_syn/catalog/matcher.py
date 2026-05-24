"""Match LineStructureRecord against the target type catalog."""

from __future__ import annotations

import logging

from scfd_syn.ast.schemas import LineStructureRecord
from scfd_syn.catalog.schema import (
    CoarseFamilyDef,
    LineMatchResult,
    SubtypeDef,
    SubtypeMatch,
    TargetCatalog,
)

logger = logging.getLogger("scfd_syn.catalog")


def match_line(
    record: LineStructureRecord,
    catalog: TargetCatalog,
) -> LineMatchResult:
    """Match a single line structure record against all enabled subtypes.

    A line can match multiple subtypes. This stage does NOT make sampling
    decisions — it only reports eligibility.
    """
    result = LineMatchResult(
        file_path=record.file_path,
        release=record.release,
        original_line_number=record.original_line_number,
        statement_kind=record.statement_kind,
        parent_node_type=record.parent_node_type,
        role_in_parent=record.role_in_parent,
        covering_node_type=record.covering_node.node_type if record.covering_node else "",
    )

    for fam, sub in catalog.all_enabled_subtypes():
        m = _match_subtype(record, fam, sub)
        result.matches.append(m)

    return result


def match_lines(
    records: list[LineStructureRecord],
    catalog: TargetCatalog,
) -> list[LineMatchResult]:
    """Match a batch of line structure records against the catalog."""
    return [match_line(r, catalog) for r in records]


def _match_subtype(
    record: LineStructureRecord,
    family: CoarseFamilyDef,
    subtype: SubtypeDef,
) -> SubtypeMatch:
    """Evaluate whether a line matches a single subtype definition."""
    match = SubtypeMatch(
        family_id=family.family_id,
        family_name=family.name,
        subtype_id=subtype.subtype_id,
        subtype_name=subtype.name,
    )

    has_stmt_rule = bool(subtype.eligible_statement_kinds)
    has_parent_rule = bool(subtype.eligible_parent_types)
    has_role_rule = bool(subtype.eligible_roles)
    has_pattern_rule = bool(subtype.eligible_node_patterns)

    stmt_ok = True
    parent_ok = True
    role_ok = True
    pattern_ok = True

    if has_stmt_rule:
        if record.statement_kind in subtype.eligible_statement_kinds:
            match.match_reasons.append(
                f"statement_kind '{record.statement_kind}' in eligible list"
            )
        else:
            stmt_ok = False
            match.reject_reasons.append(
                f"statement_kind '{record.statement_kind}' not in {subtype.eligible_statement_kinds}"
            )

    if has_parent_rule:
        if record.parent_node_type in subtype.eligible_parent_types:
            match.match_reasons.append(
                f"parent_node_type '{record.parent_node_type}' in eligible list"
            )
        else:
            parent_ok = False
            match.reject_reasons.append(
                f"parent_node_type '{record.parent_node_type}' not in {subtype.eligible_parent_types}"
            )

    if has_role_rule:
        if record.role_in_parent in subtype.eligible_roles:
            match.match_reasons.append(
                f"role_in_parent '{record.role_in_parent}' in eligible list"
            )
        else:
            role_ok = False
            match.reject_reasons.append(
                f"role_in_parent '{record.role_in_parent}' not in {subtype.eligible_roles}"
            )

    if has_pattern_rule:
        pattern_set = set(subtype.eligible_node_patterns)
        containing = set(record.containing_node_types) if record.containing_node_types else set()
        covering_type = record.covering_node.node_type if record.covering_node else ""
        matched_patterns = pattern_set & containing
        if matched_patterns:
            match.match_reasons.append(
                f"containing_node_types includes {sorted(matched_patterns)}"
            )
        elif covering_type in pattern_set:
            match.match_reasons.append(
                f"covering_node_type '{covering_type}' in eligible_node_patterns"
            )
        elif record.statement_kind in pattern_set:
            match.match_reasons.append(
                f"statement_kind '{record.statement_kind}' matches eligible_node_patterns"
            )
        else:
            pattern_ok = False
            match.reject_reasons.append(
                f"no node pattern matched in containing types or covering node"
            )

    no_rules = not (has_stmt_rule or has_parent_rule or has_role_rule or has_pattern_rule)

    if no_rules:
        match.reject_reasons.append("subtype has no matching rules defined")
        match.matched = False
    else:
        match.matched = stmt_ok and parent_ok and role_ok and pattern_ok

    return match
