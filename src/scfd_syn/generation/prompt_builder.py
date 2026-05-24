"""Prompt builder for template-controlled local generation."""

from __future__ import annotations

import json
from typing import Any

from scfd_syn.generation.directive_builder import GenerationDirective
from scfd_syn.generation.example_pool import GenerationExample
from scfd_syn.safe_call import CALL_PATTERNS
from scfd_syn.schemas.generation import GenerationRequest
from scfd_syn.schemas.template import StructuralTemplate
from scfd_syn.utils.hash import hash_string


SYSTEM_BEHAVIOR = (
    "You generate one realistic, local Java programmer mistake. "
    "Use the supplied code context only. You are not a random mutator or fuzzer."
)

FULL_FUNCTION_CHAR_LIMIT = 1200


def build_generation_request(
    template: StructuralTemplate,
    directive: GenerationDirective,
    examples: list[GenerationExample] | None = None,
    *,
    round_index: int = 0,
    temperature: float = 0.8,
    max_tokens: int = 512,
) -> GenerationRequest:
    """Create a stable prompt and request envelope for one template."""
    template_snapshot = _template_snapshot(template)
    prompt_text = build_prompt_text(template, directive, examples or [], template_snapshot)
    request_id = "genreq::" + hash_string(f"{template.template_id}:{round_index}:{directive.text}")[:16]
    return GenerationRequest(
        request_id=request_id,
        template_id=template.template_id,
        catalog_ref=template.catalog_ref,
        prompt_text=prompt_text,
        system_prompt=SYSTEM_BEHAVIOR,
        directive=directive.text,
        family_id=template.family_id,
        subtype_id=template.subtype_id,
        statement_pattern=template.statement_pattern,
        site_family=template.site_family,
        edit_family=template.edit_family,
        operator_id=template.operator_id,
        operator_constraints=_operator_constraints(template),
        template_snapshot=template_snapshot,
        temperature=temperature,
        max_tokens=max_tokens,
        round_index=round_index,
    )


def build_prompt_text(
    template: StructuralTemplate,
    directive: GenerationDirective,
    examples: list[GenerationExample],
    template_snapshot: dict[str, Any] | None = None,
) -> str:
    """Build a compact fixed-section user prompt."""
    snapshot = template_snapshot or _template_snapshot(template)
    sections = [
        "# RULES",
        _compact_rules(template),
        "# TASK",
        _compact_task(template, directive),
        "# CONTEXT",
        _compact_context(snapshot),
        "# EDITABLE",
        _allowed_edits(template),
        "# PATTERN_RULES",
        _pattern_specific_constraints(template),
        "# SAFE_CALL_MUTATION_RULES",
        _safe_call_mutation_rules(template),
        "# ACTIONS",
        _edit_action_protocol(template),
        "# OPERATOR_RULES",
        _operator_rules(template),
    ]
    if examples:
        sections.extend(["# EXAMPLE", _format_examples(examples[:1])])
    sections.extend(["# OUTPUT_CONTRACT", _compact_output_contract()])
    return "\n".join(sections)


def _compact_rules(template: StructuralTemplate) -> str:
    lines = [
        "R1 Make a realistic local programmer mistake, not a random mutation.",
        "R2 Use nearby visible symbols or same-domain literals when substituting.",
        "R3 Preserve statement kind and keep the edit minimal.",
        "R4 Do not invent APIs, variables, fields, classes, imports, or helper methods.",
        "R5 Do not change signatures, imports, class declarations, or unrelated code.",
        "R6 No no-op, tautology, duplicate branch condition, null.receiver, or absurd type edit.",
        "R7 If no safe realistic edit exists, return cannot_generate.",
    ]
    if template.visible_symbols:
        lines.append(f"Visible symbols: {', '.join(template.visible_symbols[:20])}")
    return "\n".join(lines)


def _compact_task(template: StructuralTemplate, directive: GenerationDirective) -> str:
    return "\n".join([
        f"family={template.family_id} subtype={template.subtype_id} "
        f"pattern={template.statement_pattern or 'unknown'} operator={template.operator_id or 'unspecified'}",
        _compact_fault_text(directive.text),
        "Return one edit for the target line only.",
    ])


def _compact_fault_text(text: str) -> str:
    fault = ""
    if "Fault mechanism:" in text:
        fault = text.split("Fault mechanism:", 1)[1].split(".", 1)[0].strip()
    elif "Fault:" in text:
        fault = text.split("Fault:", 1)[1].split(".", 1)[0].strip()
    return f"Fault: {fault or text[:120].strip()}"


def _compact_context(snapshot: dict[str, Any]) -> str:
    function_source = str(snapshot.get("function_source") or "")
    context_window = snapshot.get("context_window") or []
    if len(function_source) <= FULL_FUNCTION_CHAR_LIMIT:
        function_block = "function_source:\n" + function_source
    else:
        function_block = "function_source: omitted; long function. Use context_window and visible_symbols."
    return "\n".join([
        f"template_id={snapshot.get('template_id', '')}",
        f"file_path={snapshot.get('file_path', '')}",
        f"function_name={snapshot.get('function_name', '')}",
        f"target_line={snapshot.get('target_line', '')}",
        f"visible_symbols={json.dumps(snapshot.get('visible_symbols') or [], ensure_ascii=False)}",
        "context_window:",
        "\n".join(str(line) for line in context_window),
        function_block,
    ])


def _pattern_specific_constraints(template: StructuralTemplate) -> str:
    pattern = template.statement_pattern or ""
    operator_id = template.operator_id or ""
    assignment_patterns = {
        "assign_method_call",
        "assign_function_call",
        "assign_new_object",
        "assign_numeric_literal",
        "assign_other",
        "assign_null",
        "assign_boolean_literal",
        "assign_string_literal",
    }
    if pattern in {"method_call", "assign_method_call"}:
        return "\n".join([
            "- Preserve receiver and method name exactly; prefer changing one existing argument/literal/visible identifier.",
            "- Do not add call chains, duplicate method names, or rewrite no-argument calls into unrelated APIs.",
            "- If no safe argument-level edit exists, return cannot_generate.",
        ])
    if pattern == "function_call":
        return "\n".join([
            "- Must remain one invocation statement ending with ';'.",
            "- No return type, access modifier, throws clause, method declaration, or constructor declaration.",
            "- Only change existing arguments, literals, or visible variables.",
        ])
    if pattern == "return":
        return "\n".join([
            "- Must remain a return statement.",
            "- Prefer visible-variable or expression substitution; avoid return null.",
            "- Do not invent getter/helper methods or change method signature.",
        ])
    if pattern in assignment_patterns:
        return "\n".join([
            "- Preserve LHS; modify only RHS.",
            "- RHS must be type-plausible. No boolean-style call assigned to object-valued variables.",
            "- No bare method-name assignment such as x = createConsumer;",
        ])
    if pattern in {"if_condition", "for_loop", "while_loop", "other.condition_continuation"}:
        return "\n".join([
            "- Modify only predicate/boundary/comparator/visible variable.",
            "- No && true, || true, && false, || false. Do not change statement type.",
        ])
    if pattern in {"break", "continue"} or operator_id in {"M1.missing_extra_break", "M1.missing_extra_continue"}:
        return "\n".join([
            "- For missing/extra break/continue, use delete_line when removing the target line.",
            "- Do not represent deletion as an unchanged line.",
        ])
    return "- Preserve this pattern's statement kind and apply only the selected operator."


def _safe_call_mutation_rules(template: StructuralTemplate) -> str:
    if template.statement_pattern not in CALL_PATTERNS:
        return "- Not a call-supply pattern."
    return "\n".join([
        "- This is a safe-call supply target.",
        "- Preserve the receiver object exactly.",
        "- Preserve the method/function name exactly.",
        "- Do not introduce any new API, helper method, class, field, variable, or call chain.",
        "- Change exactly one existing argument when possible.",
        "- Prefer boolean, numeric, string, enum-like, or visible-variable argument substitution.",
        "- If the target call has no editable argument, return cannot_generate.",
    ])


def _edit_action_protocol(template: StructuralTemplate) -> str:
    deletion_allowed = (
        template.operator_id in {"M1.missing_extra_break", "M1.missing_extra_continue"}
        or template.statement_pattern in {"break", "continue"}
    )
    lines = [
        "- replace_line: ordinary one-line edit; after contains the edited target line.",
        "- cannot_generate: use when constraints cannot be satisfied.",
    ]
    if deletion_allowed:
        lines.append('- delete_line: deletion edit; after must be empty string.')
    else:
        lines.append("- delete_line only for selected break/continue deletion operators.")
    return "\n".join(lines)


def _template_snapshot(template: StructuralTemplate) -> dict[str, Any]:
    return {
        "template_id": template.template_id,
        "family_id": template.family_id,
        "subtype_id": template.subtype_id,
        "statement_pattern": template.statement_pattern,
        "edit_family": template.edit_family,
        "operator_id": template.operator_id,
        "file_path": template.file_path,
        "function_name": template.function_name,
        "target_line": template.target_line,
        "function_source": template.function_source,
        "context_window": template.context_window,
        "editable_slots": [
            {"slot_id": slot.slot_id, "original_text": slot.original_text}
            for slot in template.editable_slots
        ],
        "visible_symbols": template.visible_symbols,
    }


def _allowed_edits(template: StructuralTemplate) -> str:
    if not template.editable_slots:
        return "No editable slots are available. Return cannot_generate."
    lines = []
    for slot in template.editable_slots:
        lines.append(f"- slot_id={slot.slot_id}; original={slot.original_text!r}")
    return "\n".join(lines)


def _operator_rules(template: StructuralTemplate) -> str:
    rules = [
        f"operator_id must remain {template.operator_id or 'unspecified'}.",
        "No trivial edits: = null, = true, = false, = 0, empty string, && true, || true, || false, && false.",
    ]
    if template.operator_requires_context:
        rules.append("Use local context; do not introduce context-free replacements.")
    return "\n".join(rules)


def _compact_output_contract() -> str:
    return (
        "Return JSON only. Preferred schema: "
        '{"edit_action":"replace_line|delete_line|cannot_generate",'
        '"after":"edited target line; empty for delete_line",'
        '"changed_slot_ids":["slot_id"],'
        '"rationale":"max 20 words"}. '
        'For cannot_generate: {"edit_action":"cannot_generate","reason":"max 20 words"}. '
        "Do not output edited_function; the system rebuilds it."
    )


def _format_examples(examples: list[GenerationExample]) -> str:
    formatted = []
    for idx, example in enumerate(examples, start=1):
        formatted.append(
            "\n".join([
                f"Example {idx}: family={example.family_id}, subtype={example.subtype_id}, score={example.usefulness_score}",
                "original_function:",
                example.original_function,
                "edited_function:",
                example.edited_function,
                "changed_lines:",
                json.dumps(example.changed_lines, ensure_ascii=False),
                f"validation_summary: {example.validation_summary}",
            ])
        )
    return "\n\n".join(formatted)


def _operator_constraints(template: StructuralTemplate) -> dict[str, Any]:
    return {
        "operator_id": template.operator_id,
        "edit_family": template.edit_family,
        "requires_ast": template.operator_requires_ast,
        "requires_context": template.operator_requires_context,
        "forbidden_degenerate_edits": [
            "= null",
            "= true",
            "= false",
            "= 0",
            '""',
            "&& true",
            "|| true",
            "|| false",
            "&& false",
        ],
        "must_preserve_selected_operator": bool(template.operator_id),
        "target_line": template.target_line,
    }
