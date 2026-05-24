"""Tests for high-level template extraction and built-in subtype extractors."""

from scfd_syn.schemas.candidate import CandidateLocation
from scfd_syn.template import slots
from scfd_syn.template.extractor import extract_template, extraction_summary
from scfd_syn.template.registry import registered_subtypes


def _candidate(
    subtype_id: str,
    source_line: str,
    *,
    statement_kind: str = "expression_statement",
    node_type: str = "",
) -> CandidateLocation:
    function_source = "\n".join([
        "public void f(int i, int max) {",
        "  Object client = getClient();",
        f"  {source_line}",
        "}",
    ])
    return CandidateLocation(
        candidate_id=f"rel::Foo.java::{subtype_id}",
        release="rel-1.0",
        file_path="Foo.java",
        original_line_number=3,
        function_name="f",
        function_source=function_source,
        source_line=source_line,
        statement_kind=statement_kind,
        node_type=node_type,
        primary_family_id=subtype_id[:1],
        primary_subtype_id=subtype_id,
        symbol_context=["client", "message", "x", "y", "result", "i", "max"],
        context_before=["Object client = getClient();"],
        context_after=["}"],
    )


class TestTemplateExtractor:
    def test_registered_builtin_subtypes(self):
        ids = set(registered_subtypes())

        assert {"A1", "A2", "B1", "B2", "B3", "C1", "C2", "C3", "C4", "D1", "D2", "E1", "E2"} <= ids

    def test_a1_call_statement_slots(self):
        template = extract_template(_candidate("A1", "client.send(message);", node_type="method_invocation"))

        slot_types = {slot.slot_type for slot in template.editable_slots}
        assert template.extraction_success is True
        assert slots.ARGUMENT_EXPR in slot_types
        assert slots.RECEIVER_OBJECT in slot_types
        assert slots.CALLEE_SELECTOR in slot_types
        assert template.context_window == ["Object client = getClient();", "client.send(message);", "}"]
        assert template.forbidden_regions[0].reason == "function signature"

    def test_b1_assignment_rhs_slot(self):
        template = extract_template(_candidate("B1", "x = y + 1;", node_type="assignment_expression"))

        assert template.extraction_success is True
        assert template.editable_slots[0].slot_type == slots.RHS_EXPR
        assert template.editable_slots[0].original_text == "y + 1"
        assert template.constraints.preserve_statement_kind is True

    def test_b2_declaration_initializer_slot(self):
        template = extract_template(
            _candidate("B2", "String value = message.toString();", statement_kind="local_variable_declaration")
        )

        assert template.extraction_success is True
        assert template.editable_slots[0].slot_type == slots.DECLARATION_INIT_EXPR
        assert template.editable_slots[0].original_text == "message.toString()"

    def test_b3_return_value_slot(self):
        template = extract_template(_candidate("B3", "return result;", statement_kind="return_statement"))

        assert template.extraction_success is True
        assert template.editable_slots[0].slot_type == slots.RETURN_EXPR
        assert template.editable_slots[0].original_text == "result"

    def test_c1_condition_slots(self):
        template = extract_template(_candidate("C1", "if (i <= max) {", statement_kind="if_statement"))

        slot_types = {slot.slot_type for slot in template.editable_slots}
        assert template.extraction_success is True
        assert slots.CONDITION_EXPR in slot_types
        assert slots.COMPARATOR in slot_types

    def test_c2_case_literal_slot(self):
        template = extract_template(_candidate("C2", "case READY:", statement_kind="block"))

        assert template.extraction_success is True
        assert template.editable_slots[0].slot_type == slots.LITERAL_EXPR
        assert template.editable_slots[0].original_text == "READY"

    def test_c3_control_transfer_uses_full_statement(self):
        template = extract_template(_candidate("C3", "break;", statement_kind="break_statement"))

        assert template.extraction_success is True
        assert template.editable_slots[0].slot_type == slots.FULL_STATEMENT

    def test_c4_scaffold_without_clause_slot_fails_clearly(self):
        template = extract_template(_candidate("C4", "try {", statement_kind="block"))

        assert template.extraction_success is False
        assert "no stable editable clause slot" in template.failure_reason

    def test_d2_field_without_initializer_fails_clearly(self):
        template = extract_template(_candidate("D2", "private URI brokerUrl;"))

        assert template.extraction_success is False
        assert "no initializer expression slot" in template.failure_reason

    def test_unregistered_subtype_returns_failure_template(self):
        template = extract_template(_candidate("Z1", "x = y;"))

        assert template.extraction_success is False
        assert template.failure_reason == "no registered extractor for subtype Z1"

    def test_summary_counts_success_and_failure(self):
        templates = [
            extract_template(_candidate("B1", "x = y + 1;")),
            extract_template(_candidate("Z1", "x = y;")),
        ]
        summary = extraction_summary(templates)

        assert summary["total"] == 2
        assert summary["success"] == 1
        assert summary["failed"] == 1
        assert summary["per_subtype"] == {"B1": 1}
