"""Per-subtype template extractors.

Each function takes a CandidateLocation and returns a StructuralTemplate.
Extractors are registered in the registry at module import time.

Naming convention: _extract_{subtype_id_lower}
"""

from __future__ import annotations

import re
from typing import Sequence

from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.template import (
    EditableSlot,
    ForbiddenRegion,
    GenerationHint,
    StructuralTemplate,
    TemplateConstraints,
)
from scfd_syn.template import slots
from scfd_syn.template.constraints import get_constraints
from scfd_syn.template.registry import failed_template, register_extractor

SAFE_CALL_PATTERNS = {"method_call", "function_call", "assign_method_call", "assign_function_call"}
SAFE_CALL_ALLOWED_SLOT_TYPES = {slots.ARGUMENT_EXPR}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_template_id(candidate: CandidateLocation) -> str:
    return f"tpl::{candidate.candidate_id}"


def _find_target_offset(func_source: str, target_line: str) -> int:
    """Find the character offset of target_line within func_source."""
    if not target_line.strip():
        return 0
    needle = target_line.strip()
    idx = func_source.find(needle)
    return max(idx, 0)


def _find_line_span(func_source: str, target_line: str) -> tuple[int, int]:
    """Return (start, end) character offsets of target_line in func_source."""
    needle = target_line.strip()
    if not needle:
        return 0, 0
    idx = func_source.find(needle)
    if idx < 0:
        return 0, 0
    return idx, idx + len(needle)


def _make_slot(
    slot_id: str,
    slot_type: str,
    text: str,
    func_source: str,
    search_start: int = 0,
    line_number: int = 0,
    description: str = "",
) -> EditableSlot | None:
    """Create a slot by finding text within func_source."""
    if not text.strip():
        return None
    haystack = func_source or text.strip()
    idx = haystack.find(text.strip(), search_start)
    if idx < 0:
        return None
    return EditableSlot(
        slot_id=slot_id,
        slot_type=slot_type,
        original_text=text.strip(),
        start_offset=idx,
        end_offset=idx + len(text.strip()),
        line_number=line_number,
        description=description or slots.SLOT_DESCRIPTIONS.get(slot_type, ""),
    )


def _apply_safe_call_slot_policy(tpl: StructuralTemplate) -> StructuralTemplate:
    """For call-like lines, expose only argument slots by default.

    This keeps the generator from changing receivers or method names, which
    was the main source of LLM-looking API invention.
    """
    if tpl.statement_pattern not in SAFE_CALL_PATTERNS:
        return tpl
    filtered = [slot for slot in tpl.editable_slots if slot.slot_type in SAFE_CALL_ALLOWED_SLOT_TYPES]
    if not filtered:
        tpl.extraction_success = False
        tpl.failure_reason = "safe-call template has no mutable argument slot"
        tpl.editable_slots = []
        tpl.generation_hints = []
        return tpl
    tpl.editable_slots = filtered
    tpl.generation_hints = [
        GenerationHint(
            hint_type="safe_argument_mutation",
            target_slot=filtered[0].slot_id,
            description="Modify one existing argument while preserving receiver and method name",
        )
    ]
    return tpl


def _signature_forbidden(func_source: str) -> ForbiddenRegion | None:
    """Mark the function signature as forbidden."""
    idx = func_source.find("{")
    if idx < 0:
        return None
    return ForbiddenRegion(start_offset=0, end_offset=idx + 1, reason="function signature")


def _base_template(
    candidate: CandidateLocation,
    family_id: str,
    family_name: str,
    subtype_id: str,
    subtype_name: str,
) -> StructuralTemplate:
    """Construct the common fields shared by all extractors."""
    function_source = candidate.function_source or candidate.source_line
    offset = _find_target_offset(function_source, candidate.source_line)
    return StructuralTemplate(
        template_id=_make_template_id(candidate),
        candidate_id=candidate.candidate_id,
        family_id=family_id,
        family_name=family_name,
        subtype_id=subtype_id,
        subtype_name=subtype_name,
        statement_pattern=candidate.statement_pattern,
        site_family=candidate.site_family,
        policy_tier=candidate.policy_tier,
        edit_family=candidate.edit_family,
        operator_id=candidate.operator_id,
        operator_requires_ast=candidate.operator_requires_ast,
        operator_requires_context=candidate.operator_requires_context,
        catalog_ref=CatalogRef(family=family_id, subtype=subtype_id),
        function_source=function_source,
        target_line=candidate.source_line,
        target_line_number=candidate.original_line_number,
        target_line_offset=offset,
        statement_kind=candidate.statement_kind,
        node_type=candidate.node_type,
        visible_symbols=list(candidate.symbol_context),
        context_window=[*candidate.context_before, candidate.source_line, *candidate.context_after],
        context_before=list(candidate.context_before),
        context_after=list(candidate.context_after),
        file_path=candidate.file_path,
        function_name=candidate.function_name,
        release=candidate.release,
        constraints=get_constraints(family_id),
    )


def _fail_template(
    candidate: CandidateLocation,
    subtype_id: str,
    reason: str,
) -> StructuralTemplate:
    """Return a template marked as extraction failure."""
    return failed_template(candidate, subtype_id, reason)


# ---------------------------------------------------------------------------
# A: Call and Interface Interaction
# ---------------------------------------------------------------------------

def _extract_a1(candidate: CandidateLocation) -> StructuralTemplate:
    """A1: call_statement — single-line method call or constructor invocation."""
    tpl = _base_template(candidate, "A", "call_interface", "A1", "call_statement")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "A1", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    editable: list[EditableSlot] = []

    paren_open = line.find("(")
    paren_close = line.rfind(")")
    if paren_open >= 0 and paren_close > paren_open:
        args_text = line[paren_open + 1:paren_close]
        if args_text.strip():
            s = _make_slot("a1_args", slots.ARGUMENT_EXPR, args_text, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)

        callee_text = line[:paren_open].rstrip()
        dot_pos = callee_text.rfind(".")
        if dot_pos >= 0:
            receiver = callee_text[:dot_pos]
            method = callee_text[dot_pos + 1:]
            s_r = _make_slot("a1_receiver", slots.RECEIVER_OBJECT, receiver, src, start,
                             candidate.original_line_number)
            if s_r:
                editable.append(s_r)
            s_m = _make_slot("a1_callee", slots.CALLEE_SELECTOR, method, src, start,
                             candidate.original_line_number)
            if s_m:
                editable.append(s_m)

    if not editable:
        s = _make_slot("a1_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="substitute_argument", target_slot="a1_args",
                       description="Replace or reorder arguments"),
        GenerationHint(hint_type="change_receiver", target_slot="a1_receiver",
                       description="Change the object the method is called on"),
    ]
    return _apply_safe_call_slot_policy(tpl)


def _extract_a2(candidate: CandidateLocation) -> StructuralTemplate:
    """A2: call_chain_fragment — multi-line call chain or multi-arg fragment."""
    tpl = _base_template(candidate, "A", "call_interface", "A2", "call_chain_fragment")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "A2", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    editable: list[EditableSlot] = []

    paren_open = line.find("(")
    paren_close = line.rfind(")")
    if paren_open >= 0 and paren_close > paren_open:
        args_text = line[paren_open + 1:paren_close]
        if args_text.strip():
            s = _make_slot("a2_args", slots.ARGUMENT_EXPR, args_text, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)

    dot_pos = line.find(".")
    if dot_pos >= 0:
        method_part = line[dot_pos + 1:]
        paren = method_part.find("(")
        if paren > 0:
            method_name = method_part[:paren]
            s = _make_slot("a2_callee", slots.CALLEE_SELECTOR, method_name, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)

    if not editable:
        s = _make_slot("a2_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="substitute_argument", target_slot="a2_args",
                       description="Modify arguments in call chain"),
        GenerationHint(hint_type="change_callee", target_slot="a2_callee",
                       description="Change method name in chain"),
    ]
    return _apply_safe_call_slot_policy(tpl)


# ---------------------------------------------------------------------------
# B: State Update and Value Flow
# ---------------------------------------------------------------------------

def _extract_b1(candidate: CandidateLocation) -> StructuralTemplate:
    """B1: assignment_rhs — assignment or compound-assignment RHS."""
    tpl = _base_template(candidate, "B", "state_value_flow", "B1", "assignment_rhs")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "B1", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    editable: list[EditableSlot] = []

    assign_ops = [">>>=", ">>=", "<<=", "+=", "-=", "*=", "/=", "%=",
                  "&=", "|=", "^=", "="]
    op_pos = -1
    op_len = 0
    for op in assign_ops:
        p = line.find(op)
        if p >= 0 and (op == "=" and p > 0 and line[p - 1] not in "!<>="):
            op_pos = p
            op_len = len(op)
            break
        elif p >= 0 and op != "=":
            op_pos = p
            op_len = len(op)
            break

    if op_pos >= 0:
        rhs = line[op_pos + op_len:].rstrip(";").strip()
        if rhs:
            s = _make_slot("b1_rhs", slots.RHS_EXPR, rhs, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)

    if not editable:
        s = _make_slot("b1_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="change_rhs", target_slot="b1_rhs",
                       description="Substitute the right-hand side expression"),
    ]
    return tpl


def _extract_b2(candidate: CandidateLocation) -> StructuralTemplate:
    """B2: local_decl_init — local variable declaration with initializer."""
    tpl = _base_template(candidate, "B", "state_value_flow", "B2", "local_decl_init")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "B2", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    editable: list[EditableSlot] = []

    eq_pos = line.find("=")
    if eq_pos >= 0 and eq_pos + 1 < len(line) and line[eq_pos + 1] != "=":
        init_expr = line[eq_pos + 1:].rstrip(";").strip()
        if init_expr:
            s = _make_slot("b2_init", slots.DECLARATION_INIT_EXPR, init_expr, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)

    if not editable:
        s = _make_slot("b2_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="change_initializer", target_slot="b2_init",
                       description="Modify the initializer expression"),
    ]
    return tpl


def _extract_b3(candidate: CandidateLocation) -> StructuralTemplate:
    """B3: return_throw_value — return or throw statement with value."""
    tpl = _base_template(candidate, "B", "state_value_flow", "B3", "return_throw_value")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "B3", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    editable: list[EditableSlot] = []

    if line.startswith("return "):
        expr = line[7:].rstrip(";").strip()
        if expr:
            s = _make_slot("b3_ret", slots.RETURN_EXPR, expr, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)
    elif line.startswith("throw "):
        expr = line[6:].rstrip(";").strip()
        if expr:
            s = _make_slot("b3_throw", slots.THROW_EXPR, expr, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)

    if not editable:
        s = _make_slot("b3_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="change_return_value", target_slot="b3_ret",
                       description="Modify the returned/thrown expression"),
    ]
    return tpl


# ---------------------------------------------------------------------------
# C: Control Flow
# ---------------------------------------------------------------------------

def _extract_c1(candidate: CandidateLocation) -> StructuralTemplate:
    """C1: branch_loop_condition — condition line of if/while/for."""
    tpl = _base_template(candidate, "C", "control_flow", "C1", "branch_loop_condition")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "C1", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    editable: list[EditableSlot] = []

    paren_open = line.find("(")
    paren_close = line.rfind(")")
    if paren_open >= 0 and paren_close > paren_open:
        cond = line[paren_open + 1:paren_close]
        if cond.strip():
            s = _make_slot("c1_cond", slots.CONDITION_EXPR, cond, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)

            for op in ["<=", ">=", "!=", "==", "<", ">"]:
                if op in cond:
                    op_s = _make_slot("c1_cmp", slots.COMPARATOR, op, src, start,
                                      candidate.original_line_number)
                    if op_s:
                        editable.append(op_s)
                    break

    if not editable:
        s = _make_slot("c1_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="change_condition", target_slot="c1_cond",
                       description="Modify the branch/loop condition"),
        GenerationHint(hint_type="swap_comparator", target_slot="c1_cmp",
                       description="Change comparison operator (e.g. < to <=)"),
    ]
    return tpl


def _extract_c2(candidate: CandidateLocation) -> StructuralTemplate:
    """C2: switch_else_skeleton — else/case/default structural line."""
    tpl = _base_template(candidate, "C", "control_flow", "C2", "switch_else_skeleton")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "C2", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    editable: list[EditableSlot] = []

    if line.startswith("case "):
        case_val = line[5:].rstrip(":").strip()
        if case_val:
            s = _make_slot("c2_case", slots.LITERAL_EXPR, case_val, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)
    elif "else if" in line or line.startswith("} else if"):
        paren_open = line.find("(")
        paren_close = line.rfind(")")
        if paren_open >= 0 and paren_close > paren_open:
            cond = line[paren_open + 1:paren_close]
            if cond.strip():
                s = _make_slot("c2_cond", slots.CONDITION_EXPR, cond, src, start,
                               candidate.original_line_number)
                if s:
                    editable.append(s)

    if not editable:
        s = _make_slot("c2_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="modify_branch_structure", target_slot="c2_case",
                       description="Change case value or else-if condition"),
    ]
    return tpl


def _extract_c3(candidate: CandidateLocation) -> StructuralTemplate:
    """C3: break_continue_transfer — break/continue/labelled transfer."""
    tpl = _base_template(candidate, "C", "control_flow", "C3", "break_continue_transfer")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "C3", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    s = _make_slot("c3_stmt", slots.FULL_STATEMENT, line, src, start,
                   candidate.original_line_number)
    tpl.editable_slots = [s] if s else []

    tpl.generation_hints = [
        GenerationHint(hint_type="remove_or_swap_transfer",
                       description="Remove break/continue or swap break<->continue"),
    ]
    return tpl


def _extract_c4(candidate: CandidateLocation) -> StructuralTemplate:
    """C4: try_catch_finally — catch/finally/synchronized block body."""
    tpl = _base_template(candidate, "C", "control_flow", "C4", "try_catch_finally")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "C4", "empty source line")

    forbidden = []
    sig = _signature_forbidden(src)
    if sig:
        forbidden.append(sig)
    tpl.forbidden_regions = forbidden

    editable: list[EditableSlot] = []

    if "catch" in line:
        paren_open = line.find("(")
        paren_close = line.rfind(")")
        if paren_open >= 0 and paren_close > paren_open:
            exception_type = line[paren_open + 1:paren_close].strip()
            parts = exception_type.split()
            if parts:
                s = _make_slot("c4_exc_type", slots.TYPE_REFERENCE, parts[0], src, start,
                               candidate.original_line_number)
                if s:
                    editable.append(s)

    if not editable:
        return _fail_template(
            candidate,
            "C4",
            "try/catch/finally scaffold line has no stable editable clause slot",
        )

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="modify_exception_handling",
                       description="Change exception type or handler body"),
    ]
    return tpl


# ---------------------------------------------------------------------------
# D: Declaration and Signature
# ---------------------------------------------------------------------------

def _extract_d1(candidate: CandidateLocation) -> StructuralTemplate:
    """D1: method_constructor_sig — method or constructor signature."""
    tpl = _base_template(candidate, "D", "declaration_signature", "D1", "method_constructor_sig")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "D1", "empty source line")

    tpl.forbidden_regions = []

    editable: list[EditableSlot] = []

    paren_open = line.find("(")
    paren_close = line.rfind(")")
    if paren_open >= 0 and paren_close > paren_open:
        params = line[paren_open + 1:paren_close].strip()
        if params:
            s = _make_slot("d1_params", slots.ARGUMENT_EXPR, params, src, start,
                           candidate.original_line_number,
                           description="Method/constructor parameters")
            if s:
                editable.append(s)

    words = line[:paren_open].split() if paren_open >= 0 else line.split()
    for w in words:
        if w in ("public", "private", "protected", "static", "final",
                 "abstract", "synchronized", "native", "void", "throws", "{"):
            continue
        if w[0].isupper() and w not in ("String", "Object"):
            s = _make_slot("d1_ret_type", slots.TYPE_REFERENCE, w, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)
            break

    if not editable:
        s = _make_slot("d1_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.constraints = TemplateConstraints(
        max_changed_lines=1,
        max_changed_slots=1,
        preserve_statement_kind=True,
        preserve_control_flow_topology=True,
        preserve_signature_by_default=False,
    )
    tpl.generation_hints = [
        GenerationHint(hint_type="modify_signature",
                       description="Change parameter types, names, or return type"),
    ]
    return tpl


def _extract_d2(candidate: CandidateLocation) -> StructuralTemplate:
    """D2: field_class_init — field declaration or class-level init."""
    tpl = _base_template(candidate, "D", "declaration_signature", "D2", "field_class_init")
    src = candidate.function_source
    line = candidate.source_line.strip()
    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "D2", "empty source line")

    tpl.forbidden_regions = []

    editable: list[EditableSlot] = []

    eq_pos = line.find("=")
    if eq_pos >= 0 and eq_pos + 1 < len(line) and line[eq_pos + 1] != "=":
        init = line[eq_pos + 1:].rstrip(";").strip()
        if init:
            s = _make_slot("d2_init", slots.DECLARATION_INIT_EXPR, init, src, start,
                           candidate.original_line_number)
            if s:
                editable.append(s)

    if not editable:
        return _fail_template(
            candidate,
            "D2",
            "field or class initializer line has no initializer expression slot",
        )

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="change_field_initializer",
                       description="Modify field default value or type"),
    ]
    return tpl


# ---------------------------------------------------------------------------
# E: File and Type Scaffolding
# ---------------------------------------------------------------------------

def _extract_e1(candidate: CandidateLocation) -> StructuralTemplate:
    """E1: import_annotation — import statement or annotation."""
    tpl = _base_template(candidate, "E", "file_type_scaffold", "E1", "import_annotation")
    src = candidate.function_source
    line = candidate.source_line.strip()

    if not src:
        src = line
        tpl.function_source = src

    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "E1", "empty source line")

    tpl.forbidden_regions = []

    s = _make_slot("e1_stmt", slots.FULL_STATEMENT, line, src, start,
                   candidate.original_line_number)
    tpl.editable_slots = [s] if s else []

    tpl.generation_hints = [
        GenerationHint(hint_type="change_import",
                       description="Modify import path or annotation"),
    ]
    return tpl


def _extract_e2(candidate: CandidateLocation) -> StructuralTemplate:
    """E2: class_interface_header — class/interface/enum declaration header."""
    tpl = _base_template(candidate, "E", "file_type_scaffold", "E2", "class_interface_header")
    src = candidate.function_source
    line = candidate.source_line.strip()

    if not src:
        src = line
        tpl.function_source = src

    start, end = _find_line_span(src, line)

    if not line:
        return _fail_template(candidate, "E2", "empty source line")

    tpl.forbidden_regions = []

    editable: list[EditableSlot] = []

    for keyword in ["extends", "implements"]:
        kw_pos = line.find(keyword)
        if kw_pos >= 0:
            after = line[kw_pos + len(keyword):].strip().rstrip("{").strip()
            if after:
                s = _make_slot(f"e2_{keyword}", slots.TYPE_REFERENCE, after, src, start,
                               candidate.original_line_number,
                               description=f"Type in {keyword} clause")
                if s:
                    editable.append(s)

    if not editable:
        s = _make_slot("e2_stmt", slots.FULL_STATEMENT, line, src, start,
                       candidate.original_line_number)
        if s:
            editable.append(s)

    tpl.editable_slots = editable
    tpl.generation_hints = [
        GenerationHint(hint_type="change_type_hierarchy",
                       description="Modify extends/implements clause"),
    ]
    return tpl


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

_EXTRACTORS = {
    "A1": _extract_a1,
    "A2": _extract_a2,
    "B1": _extract_b1,
    "B2": _extract_b2,
    "B3": _extract_b3,
    "C1": _extract_c1,
    "C2": _extract_c2,
    "C3": _extract_c3,
    "C4": _extract_c4,
    "D1": _extract_d1,
    "D2": _extract_d2,
    "E1": _extract_e1,
    "E2": _extract_e2,
}


def register_all() -> None:
    """Register all built-in extractors."""
    for subtype_id, fn in _EXTRACTORS.items():
        register_extractor(subtype_id, fn)


register_all()
