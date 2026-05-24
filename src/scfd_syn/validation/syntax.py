"""Syntax and output-contract validation."""

from __future__ import annotations

import re

from scfd_syn.ast.parser import parse_java_source
from scfd_syn.schemas.generation import GeneratedSample
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.schemas.validation import ValidationPass
from scfd_syn.validation.common import fail_result, has_balanced_delimiters, pass_result


SIGNATURE_RE = re.compile(r"\b(?:public|protected|private)?\s*(?:static\s+)?[\w<>\[\]]+\s+\w+\s*\([^)]*\)\s*(?:throws\s+[\w.,\s]+)?\{")

_DELETION_OPERATORS = frozenset({
    "M1.missing_extra_break",
    "M1.missing_extra_continue",
})


def validate_syntax(sample: GeneratedSample, template: StructuralTemplate):
    """Check parseability, output completeness, signature, and metadata consistency."""
    if not sample.postprocess_success:
        return fail_result(ValidationPass.SYNTAX, sample.failure_reason or "postprocess failed")
    if not sample.edited_function:
        return fail_result(ValidationPass.SYNTAX, "missing edited_function")
    if not sample.changed_lines:
        return fail_result(ValidationPass.SYNTAX, "missing changed_lines")
    edited_text = sample.edited_line if sample.edited_line is not None else "\n".join(sample.changed_lines)
    if _same_statement(edited_text, template.target_line):
        return fail_result(ValidationPass.SYNTAX, "no-op edit")
    if not edited_text.strip() and _operator_id(sample) not in _DELETION_OPERATORS:
        return fail_result(ValidationPass.SYNTAX, "empty edit for non-deletion operator")
    if sample.metadata.get("template_id") != template.template_id:
        return fail_result(ValidationPass.SYNTAX, "metadata template_id mismatch")
    if sample.metadata.get("family_id") and sample.metadata.get("family_id") != template.family_id:
        return fail_result(ValidationPass.SYNTAX, "metadata family_id mismatch")
    if sample.metadata.get("subtype_id") and sample.metadata.get("subtype_id") != template.subtype_id:
        return fail_result(ValidationPass.SYNTAX, "metadata subtype_id mismatch")
    if not has_balanced_delimiters(sample.edited_function):
        return fail_result(ValidationPass.SYNTAX, "edited function has unbalanced delimiters")

    wrapped = _wrap_if_needed(sample.edited_function)
    parsed = parse_java_source(wrapped)
    if not parsed.success or parsed.has_errors:
        return fail_result(ValidationPass.SYNTAX, "edited function is not parseable", parse_error=parsed.error_message)

    if template.function_name and template.constraints.preserve_signature_by_default:
        if template.function_name not in _signature_text(sample.edited_function):
            return fail_result(ValidationPass.SYNTAX, "signature is no longer recognizable")

    return pass_result(ValidationPass.SYNTAX, "syntax ok")


def _wrap_if_needed(source: str) -> str:
    if "class " in source:
        return source
    if SIGNATURE_RE.search(source):
        return "class __SCFDSynWrapper {\n" + source + "\n}"
    return "class __SCFDSynWrapper {\nvoid __scfd() {\n" + source + "\n}\n}"


def _signature_text(source: str) -> str:
    first = source.strip().split("{", 1)[0]
    return first


def _same_statement(left: str, right: str) -> bool:
    return _normalize_statement(left) == _normalize_statement(right)


def _normalize_statement(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _operator_id(sample: GeneratedSample) -> str:
    return sample.operator_id or sample.metadata.get("operator_id") or sample.metadata.get("operator") or ""
