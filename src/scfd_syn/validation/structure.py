"""Structure validation for template-controlled edits."""

from __future__ import annotations

import re

from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.schemas.validation import ValidationPass
from scfd_syn.validation.common import (
    fail_result,
    pass_result,
    statement_kind_for_line,
    statement_kinds_compatible,
)


CONTROL_TOKENS = ("if", "for", "while", "switch", "case", "try", "catch", "finally", "break", "continue", "return", "throw")
_SIGNATURE_LINE_RE = re.compile(
    r"^\s*(?:public|protected|private)?\s*"
    r"(?:(?:static|final|abstract|synchronized|native)\s+)*"
    r"(?:[\w<>?,\[\].]+\s+)?[A-Za-z_]\w*\s*\([^;{}]*\)\s*"
    r"(?:throws\s+[\w.,\s]+)?(?:;|\{)?\s*$"
)

# Operators that intentionally add or remove control-flow keywords (break/continue).
# These must be exempt from the control-flow topology check.
_TOPOLOGY_EXEMPT_OPERATORS = frozenset({
    "M1.missing_extra_break",
    "M1.missing_extra_continue",
    "M1.break_to_continue",
    "M1.continue_to_break",
})


def validate_structure(sample: GeneratedSample, template: StructuralTemplate):
    """Check slot scope, statement-kind preservation, forbidden regions, and topology."""
    changed_slot_ids = set(sample.metadata.get("changed_slot_ids") or [])
    allowed_slot_ids = {slot.slot_id for slot in template.editable_slots}
    if changed_slot_ids and not changed_slot_ids <= allowed_slot_ids:
        return fail_result(
            ValidationPass.STRUCTURE,
            "changed slot outside allowed slots",
            changed_slot_ids=sorted(changed_slot_ids),
            allowed_slot_ids=sorted(allowed_slot_ids),
        )

    if len(sample.changed_lines) > template.constraints.max_changed_lines:
        return fail_result(ValidationPass.STRUCTURE, "too many changed lines")
    if changed_slot_ids and len(changed_slot_ids) > template.constraints.max_changed_slots:
        return fail_result(ValidationPass.STRUCTURE, "too many changed slots")

    if (
        sample.edited_line
        and template.statement_pattern != "method_signature"
        and template.statement_kind != "method_declaration"
        and _looks_like_method_signature(sample.edited_line)
    ):
        return fail_result(
            ValidationPass.STRUCTURE,
            "method signature changed",
            edited_line=sample.edited_line,
        )

    if template.constraints.preserve_statement_kind and sample.edited_line:
        edited_kind = statement_kind_for_line(sample.edited_line)
        if template.statement_kind and edited_kind:
            if not statement_kinds_compatible(template.statement_kind, edited_kind):
                return fail_result(
                    ValidationPass.STRUCTURE,
                    "statement kind changed",
                    original_statement_kind=template.statement_kind,
                    edited_statement_kind=edited_kind,
                )

    if sample.edited_function and template.forbidden_regions:
        for region in template.forbidden_regions:
            original = template.function_source[region.start_offset:region.end_offset]
            edited = sample.edited_function[region.start_offset:region.end_offset]
            if original != edited:
                return fail_result(ValidationPass.STRUCTURE, "forbidden region changed", reason=region.reason)

    if template.constraints.preserve_control_flow_topology and sample.edited_function:
        # Exempt operators that intentionally alter break/continue
        operator_id = sample.metadata.get("operator_id") or sample.metadata.get("operator") or ""
        if operator_id not in _TOPOLOGY_EXEMPT_OPERATORS:
            if _control_signature(template.function_source) != _control_signature(sample.edited_function):
                return fail_result(ValidationPass.STRUCTURE, "control-flow topology changed")

    return pass_result(ValidationPass.STRUCTURE, "structure ok")


def _control_signature(source: str) -> list[str]:
    sig: list[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        for tok in CONTROL_TOKENS:
            if stripped.startswith(tok) or stripped.startswith("} " + tok):
                sig.append(tok)
                break
    return sig


def _looks_like_method_signature(line: str) -> bool:
    stripped = line.strip()
    if not stripped or "=" in stripped:
        return False
    if stripped.startswith(("if", "for", "while", "switch", "catch", "return", "throw", "new ")):
        return False
    prefix = stripped.split("(", 1)[0].strip()
    if "." in prefix:
        return False
    if not _SIGNATURE_LINE_RE.match(stripped):
        return False
    tokens = prefix.split()
    modifiers = {"public", "protected", "private", "static", "final", "abstract", "synchronized", "native"}
    core_tokens = [tok for tok in tokens if tok not in modifiers]
    if len(core_tokens) >= 2:
        return True
    return bool(core_tokens and core_tokens[0][:1].isupper() and stripped.endswith("{"))
